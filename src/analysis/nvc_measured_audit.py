"""Public-record and frozen-model components of the Wu v2 audit."""
from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import signal, stats

from src.analysis import nvc_coupling as nvc
from src.data.channel_geometry import project_head_topview
from src.data.clean_physiology_cache import CleanPhysiologyCacheIndex
from src.data.downstream_input_cache import DownstreamInputDataset
from src.data.registry import list_raw_datasets
from src.data.unified_physiology import load_cached_fnirs_record, load_native_eeg_record
from src.data.window_exclusions import paired_window_excluded
from src.foundation.all_channel_span import NativeSpanReader, masked_wave, neighbors
from src.foundation.typed_span import view_codes
from src.inference.observation_baselines import eeg_band_power, ridge_fit, ridge_predict
from src.tokenizers.dual_component_tokenizer import build_base_tokenizer
from src.utils.io import save_npz_atomic

ROOT = Path(__file__).resolve().parents[2]
RUN = Path('experiments/runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2')
CONFIG = ROOT / 'experiments/configs/physiology_semantic_tokenizer/nvc_coupling_audit_v2.yaml'
PUBLIC = ('train', 'validation')
BANDS = ((1,4), (4,8), (8,13), (13,30), (30,45))
BAND_NAMES = ('delta', 'theta', 'alpha', 'beta', 'gamma')
AXES = ('HbO', 'HbR', 'opp', 'com')


def load_contract(path=CONFIG):
    c = yaml.safe_load(Path(path).read_text())
    a = c['audit']
    retained = yaml.safe_load(CONFIG.with_name('nvc_coupling_audit_v1.yaml').read_text())['stage_2']['checkpoints']
    if (c['schema_version'] != 2 or c['experiment_id'] != 'nvc_coupling_audit_v2'
            or Path(c['output_namespace']) != RUN or c['protected_data_access'] is not False
            or tuple(c['data']['partitions']) != PUBLIC or c['data']['group_by'] != 'subject'
            or set(c['data']['datasets']) != {r.dataset_id for r in list_raw_datasets()}
            or c['data']['downstream'] != 'data/cache/physiology_downstream_v2'
            or c['data']['measurement'] != 'data/cache/physiology_semantic_clean_v6'
            or a['public_subjects'] != dict(train=60, validation=20) or a['public_records'] != 616
            or tuple(a['bands']) != BAND_NAMES or tuple(a['axes']) != AXES
            or a['fir_lags_s'] != list(range(0,13,2)) or a['ar_samples'] != [1,2]
            or a['geometry']['k'] != 3 or a['context']['mask_slots'] != [5,11]
            or c['stage_2']['checkpoints'] != retained):
        raise ValueError('invalid public-only v2 contract')
    return c


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        f.write(value)
    os.replace(f.name, path)


def write_json(path, value):
    def native(v):
        if isinstance(v, (np.generic, np.ndarray)):
            return native(v.tolist())
        if isinstance(v, dict):
            return {str(k):native(w) for k,w in v.items()}
        if isinstance(v, (tuple, list)):
            return [native(w) for w in v]
        return None if isinstance(v,float) and not np.isfinite(v) else v
    atomic_text(path, json.dumps(native(value), indent=2, allow_nan=False)+'\n')


class PublicSamples:
    """Validate partition and record identity ahead of every signal open."""
    def __init__(self, cfg, split):
        if split not in PUBLIC or cfg['protected_data_access'] is not False:
            raise ValueError('only train and validation are public')
        self.split = split
        self.reader = DownstreamInputDataset(ROOT/cfg['data']['downstream'], split=split)
        plan = self.reader.plan
        self.records = {r['join_key']:r for r in plan['records'] if r['split']==split}
        partitions=plan['subject_partitions']
        roster=json.loads((self.reader.root/'migration_plan.json').read_text())['subject_partitions']
        if partitions!=roster or any(len(set().union(*v.values()))!=sum(map(len,v.values())) for v in partitions.values()):
            raise ValueError('downstream partition membership mismatch before signal access')
        self.subjects = {ds:set(v[split]) for ds,v in partitions.items()}
        self.planned = defaultdict(list)
        for row in plan['samples']:
            if row['split'] == split:
                self.check(row)
                self.planned[row['join_key']].append(row['id'])
        self.indices = defaultdict(list)
        for i,row in enumerate(self.reader.samples):
            self.check(row)
            self.indices[row['join_key']].append(i)

    def check(self, row):
        ds, sub, key = row['dataset'], row['subject'], row['join_key']
        if (row['split'] != self.split or sub not in self.subjects[ds] or key not in self.records
                or key != '|'.join((ds,sub,row['record']))):
            raise ValueError('sample outside public record roster')
        rec = self.reader.records[key]
        if (rec.join_key != key or rec.npz_path.resolve() !=
                (self.reader.root/'records'/ds/sub/row['record']).resolve()):
            raise ValueError('record path or identity mismatch')

    def __getitem__(self, i):
        self.check(self.reader.samples[i])
        return self.reader[i]


def coordinates(rows):
    xyz, xy = np.full((len(rows),3),np.nan), np.full((len(rows),2),np.nan)
    for i,r in enumerate(rows):
        v = np.asarray([r.get(k) for k in 'xyz'],float)
        if not np.isfinite(v).all():
            continue
        try:
            q = project_head_topview(r)
        except ValueError:
            continue
        if r['coordinate_system'] == 'refed_paper_layout_2d_v1':
            xyz[i], xy[i] = [*q,0], q
        elif np.linalg.norm(v) > 0:
            xyz[i], xy[i] = v/np.linalg.norm(v), q
    return xyz, xy


def spatial_pairs(eeg_xyz, hb_xyz, supported_eeg, supported_hb, k, radius):
    """One near and matched-count far index list per Hb site. Missing sites have no edges."""
    dist = np.linalg.norm(hb_xyz[:,None]-eeg_xyz[None],axis=-1)
    near, far = [], []
    for s,row in enumerate(dist):
        ordered = np.flatnonzero(np.isfinite(row) & supported_eeg & supported_hb[s])
        ordered = ordered[np.argsort(row[ordered],kind='stable')]
        close = ordered[row[ordered]<=radius][:k]
        near.append(close)
        far.append(ordered[::-1][:len(close)])
    return near, far


def log_bandpower(wave):
    """Complete native time × channel, 100 ms bins. DSR uses its available prefix."""
    power = eeg_band_power(wave, BANDS)
    value = np.log(np.maximum(power,np.finfo(float).tiny))
    return value - value[:50].mean(0)


def layout(sample, cfg):
    names = sample['channel_names']
    hnames = [s[:-4] for s in names['fnirs'] if s.endswith('_HbO')]
    hi = np.array([[names['fnirs'].index(n+'_'+c) for c in ('HbO','HbR')] for n in hnames])
    geo = sample['channel_geometry']
    ep, exy = coordinates(geo['eeg'])
    hp, hxy = coordinates([geo['fnirs'][j] for j in hi[:,0]])
    evalid = sample['valid_mask']['eeg'].any(-1)
    hvalid = sample['valid_mask']['fnirs'][hi].any(-1).all(1)
    radius = cfg['geometry']['REFED_planar_radius' if sample['dataset']=='refed' else 'radius']
    near,far = spatial_pairs(ep,hp,evalid,hvalid,cfg['geometry']['k'],radius)
    return dict(names=[names['eeg'],hnames], hi=hi, xyz=[ep,hp], xy=[exy,hxy], near=near,far=far,
                elive=evalid,hlive=hvalid, radius=radius)


def _traces(eeg, hb, site, neighbors_key='near', region=None, nearest=False):
    """Equal site-weighted EEG neighborhood versus the same Hb sites; time × seven features."""
    live = [(i, v[:1] if nearest else v) for i,v in enumerate(site[neighbors_key])
            if len(v) and (region is None or (site['xy'][1][i,0]<0)==(region=='left'))]
    if not live:
        return np.full((len(eeg),7),np.nan,dtype='f')
    x = np.mean([eeg[:,v].mean(1) for _,v in live],axis=0)
    y = hb[:,[i for i,_ in live]].mean(1)
    return np.column_stack((x,y)).astype('f')


def _valid_prefix(sample, site):
    valid = sample['valid_mask']
    if not site['elive'].any() or not site['hlive'].any():
        return 0
    ev = valid['eeg'][site['elive']].all(0).reshape(-1,20).all(1)
    hv = valid['fnirs'][site['hi'][site['hlive']]].all((0,1))
    supported = ev & hv
    return int(np.argmax(~supported)) if not supported.all() else len(supported)


def _donors(rows):
    """Same subject, record, condition and independent nonoverlapping windows, deterministic rotation."""
    indices = {}
    for i, r in enumerate(rows):
        group = (r['dataset'],r['subject'],r['record'],r.get('condition'))
        choices = [j for j,s in enumerate(rows)
                   if (s['dataset'],s['subject'],s['record'],s.get('condition'))==group
                   and (s['dependency_id']!=r['dependency_id'] or r['dataset']=='refed')
                   and all(s[a]+s['duration_s'] <= r[a]+1e-7 or r[a]+r['duration_s'] <= s[a]+1e-7
                           for a in ('eeg_start_s','hb_start_s'))]
        if choices:
            indices[i] = choices[i%len(choices)]
    return indices


class FrozenModels:
    """Strictly restore each archived architecture and its own normalization and reader."""
    def __init__(self,cfg,device):
        from experiments.scripts.run_typed_span import Model, SIZES, P
        self.device = torch.device(device)
        paths = [ROOT/item['path'] for item in cfg['stage_2']['checkpoints']]
        self.bundles, self.ledgers, self.native = {}, {}, {}
        parent = paths[0].parents[2]
        self.panels = yaml.safe_load((parent/'resolved.yaml').read_text())['sites']
        prep = json.loads((parent/'prepared.json').read_text())
        scaleroot = ROOT/prep['source']
        scales = json.loads((scaleroot/'scales.json').read_text())
        if scales['fitting_split'] != 'train':
            raise ValueError('unexpected model scale partition')
        self.scales = scales['positions']
        self.sources = {}
        for k,path in enumerate(paths[:3]):
            run = path.parents[2]
            name = ('joint17','joint43','independent17')[k]
            base = (parent.parents[1]/'single_vq_aligned/20261126_v1' if k<2 else run.parent/'aligned')
            nets = []
            for mod in ('eeg','hb'):
                spec = json.loads((base/mod/'resolved_config.json').read_text())
                nets.append(build_base_tokenizer(spec['training'],spec['task'],single_id_spectrum=mod=='eeg'))
            model = Model('joint',nets)
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
            done = json.loads((path.parent/'done.json').read_text())
            if done['status']!='completed' or done['arm']!='joint' or done['steps']!=1536:
                raise ValueError('nonterminal joint checkpoint')
            self.bundles[name] = (model.nets.eval().to(device),model.reader.eval().to(device),done['gains'])
            ledger = pd.read_csv(run/'events.csv',dtype={'subject':str})
            if not set(ledger.split)<=set(PUBLIC) or ledger.groupby(['dataset','subject']).split.nunique().max()>1:
                raise ValueError('invalid model cohort')
            self.ledgers[name] = set(map(tuple,ledger.loc[ledger.split=='train',['dataset','subject','task']].values))
            self.sources[name] = dict(path=str(path.relative_to(ROOT)),ledger=str((run/'events.csv').relative_to(ROOT)),
                                      train=sorted(self.ledgers[name]), tasks=sorted(ledger.task.unique()))
        for seed,path in zip((17,43),paths[3:5]):
            spec = yaml.safe_load((path.parents[1]/'resolved.yaml').read_text())
            g = spec['geometry']
            model = NativeSpanReader(SIZES,96,P['paths']['support_seconds'],g['neighbors'],g['maximum_unit_chord'])
            ck = torch.load(path,map_location='cpu',weights_only=True)
            if set(ck) != {'seed','step','reader','optimizer'} or (ck['seed'],ck['step']) != (seed,1536):
                raise ValueError('native checkpoint schema')
            model.load_state_dict(ck['reader'],strict=True)
            name = f'joint{seed}'
            self.native[name] = model.eval().to(device)
            self.sources[f'native{seed}'] = dict(parent=name,ledger=self.sources[name]['ledger'],
                                                 path=str(path.relative_to(ROOT)))
        nets = []
        for mod,path in zip(('eeg','hb'),paths[5:]):
            spec = json.loads((path.parents[2]/'resolved_config.json').read_text())
            saved = torch.load(path,weights_only=False,map_location='cpu')
            trained = json.loads((path.parents[2]/'trained.json').read_text())
            if saved['signature']!=trained['signature'] or saved['step']!=10000:
                raise ValueError('aligned tokenizer identity')
            model = build_base_tokenizer(spec['training'],spec['task'],single_id_spectrum=mod=='eeg')
            model.load_state_dict(saved['model_state'],strict=True)
            for branch in 'SO':
                if tuple(model.branches[branch]['quantizer'].codebook.shape)!=((8192 if mod=='eeg' else 1024),128):
                    raise ValueError('aligned codebook dimensions')
            nets.append(model.eval().to(device))
        self.bundles['aligned'] = (nets,None,{})
        g0 = json.loads((scaleroot/'plan.json').read_text())
        self.sources['aligned'] = dict(paths=[str(p.relative_to(ROOT)) for p in paths[5:]],
                                      ledger=str((scaleroot/'plan.json').relative_to(ROOT)),
                                      cohort=g0['subjects'],prior_development=spec['training']['data']['validation_subjects'],
                                      training_record_coverage=sorted({(w['row']['dataset'],w['row']['subject'],
                                          w['metadata']['source']['native_record']) for w in g0['windows']
                                          if w['row']['split']=='train' and w['train_starts_s']}),
                                      task='continuous waveform S/O positions; no event-class objective')
        self.aligned_train = {(r['dataset'],str(r['subject'])) for r in g0['subjects'] if r['split']=='train'}
        self.projection = torch.as_tensor(np.random.default_rng(17).normal(size=(128,4))/np.sqrt(128),
                                          device=device,dtype=torch.float32)

    def cohort(self,key,row):
        ds,s,t = (row[k] for k in ('dataset','subject','task'))
        if key=='aligned':
            return 'in_cohort_train' if (ds,s) in self.aligned_train else 'held_subject_validation'
        if t not in self.sources[key]['tasks']:
            return 'cross_dataset_transfer' if ds not in {k[0] for k in self.ledgers[key]} else 'cross_task_transfer'
        if (ds,s,t) in self.ledgers[key]:
            return 'in_cohort_train'
        return 'held_subject_validation' if row['split']=='validation' else 'outside_training_roster'

    def tensors(self,sample,site,gain):
        def tensor(a):
            return torch.as_tensor(np.asarray(a),device=self.device).unsqueeze(0)
        hi = site['hi']
        x = np.asarray(sample['eeg']).reshape(-1,15,400)
        y = sample['fnirs'][hi].reshape(-1,2,15,20).transpose(0,2,3,1).reshape(-1,15,40)
        valid = [sample['valid_mask']['eeg'].reshape(x.shape).all(-1),
                 sample['valid_mask']['fnirs'][hi].reshape(-1,2,15,20).all((1,3))]
        scales = []
        raw = []
        for m,(mod,a) in enumerate(zip(('eeg','hb'),(x,y))):
            table = self.scales[mod][sample['dataset']]
            fallback = np.median([v['scale'] for v in table.values()])
            scale = np.array([table.get(n,{'scale':fallback})['scale'] for n in site['names'][m]]) / (gain if m else 1)
            if not np.all(np.isfinite(scale)&(scale>0)):
                raise ValueError('invalid frozen site scale')
            scales.append(scale)
            valid[m] &= np.isfinite(a).all(-1)
            raw.append(tensor(np.where(valid[m][...,None],a/scale[:,None,None],0).astype('f')))
        return raw,[tensor(v) for v in valid],[tensor(v.astype('f')) for v in site['xyz']], [
            tensor(v.astype('f')) for v in site['xy']],scales


def cross_edges(xyz,valid,count,radius,distant):
    idx, edges = neighbors(xyz[1], xyz[0],count,radius,source_live=valid[0].any(-1))
    if distant:
        dist = torch.cdist(xyz[1].nan_to_num(),xyz[0].nan_to_num())
        good = xyz[1].isfinite().all(-1)[:,:,None] & xyz[0].isfinite().all(-1)[:,None,:] & valid[0].any(-1)[:,None,:]
        idx = dist.masked_fill(~good,-torch.inf).topk(idx.shape[-1],largest=True).indices
    return idx,edges


def _context_scores(logits,ids,nets,mask,preferred,distance,radius):
    """Assign every arm's target to the identical paired-attention lag and near-edge distance bin."""
    scores=[]
    position=mask.nonzero()
    if not len(position):
        return scores
    slot=position[:,-1].cpu().numpy()
    dist=distance[:,:,None].expand_as(mask)[mask].cpu().numpy()
    for b,logit in enumerate(logits):
        y=ids[b][mask]
        observed=logit[mask]
        book=nets[1].branches['SO'[b]]['quantizer'].codebook
        loss=torch.nn.functional.cross_entropy(observed,y,reduction='none').cpu().numpy()
        err=(book[observed.argmax(-1)]-book[y]).square().mean(-1).cpu().numpy()
        lag=preferred[b][mask].cpu().numpy()
        bins=[(int(k),None,'all',slot==k) for k in np.unique(slot)]
        for k in np.unique(lag):
            for close,name in [(True,'inner'),(False,'outer')]:
                use=(lag==k)&np.isfinite(dist)&((dist<=radius/2)==close)
                if use.any():
                    bins.append((-1,int(k),name,use))
        for t,k,geometry,use in bins:
            scores.append(dict(branch='SO'[b],target_slot=t,paired_peak_lag_s=k,
                               distance_bin=geometry,mean_near_distance=float(dist[use].mean()),
                               n=int(use.sum()),nll=float(loss[use].mean()),vector_mse=float(err[use].mean())))
    return scores


def _preferred_lag(trace,native):
    output=[]
    for b in range(2):
        weights=[]
        for a in range(2):
            w=trace[2+b,a]['weights'] if native else trace[2*a+b]
            w=w[...,:-1]
            weights.append(w.unflatten(-1,(-1,15)).sum(-2) if native else w)
        mass=weights[0]+weights[1]
        output.append(2*(torch.arange(15,device=mass.device)-mass.argmax(-1)))
    return output


def _attention(trace,mask,native,reader):
    """Average attended mass and content-free kernel for hidden queries, by physical lag."""
    rows = []
    for a in range(2):
        for b in range(2):
            link = reader.paths[2*a+b]
            if native:
                part = trace[2+b,a]
                w = part['weights'][...,:-1].unflatten(-1,(-1,15)).sum(-2)
                kernel = part['kernel'][...,:-1].unflatten(-1,(-1,15)).sum(-2)
            else:
                w = trace[2*a+b][...,:-1]
                prior = (link.prior + link.basis@link.kernel).masked_fill(~link.allowed,-torch.inf)
                kernel = torch.nn.functional.pad(prior,(0,1)).softmax(-1)[...,:-1].expand_as(w)
            slots = torch.arange(15,device=w.device)
            dt = slots[:,None]-slots
            active = mask[...,None] & link.allowed
            for k in dt[link.allowed].unique().tolist():
                use = active & (dt==k)
                if use.any():
                    rows.append(dict(path='SO'[a]+'-'+ 'SO'[b],lag_s=2*k,gate=float(link.gate),
                                     weight=float(w[use].mean()),kernel=float(kernel[use].mean()),opportunities=int(use.sum())))
    return rows


@torch.inference_mode()
def inspect_model(models,key,sample,donor,site,steps):
    """Use complete visible slots only; recover physical-unit hard decodes and paired controls."""
    nets, typed, gains = models.bundles[key]
    gain = gains.get(sample['task'],1.)
    raw,valid,xyz,xy,scales = models.tensors(sample,site,gain)
    codes, ids, latents, dec = [], [], [], []
    for m,net in enumerate(nets):
        wave = masked_wave(raw[m],valid[m],m)
        latent = net.encode_continuous(wave.flatten(0,1))
        q = [net.branches[b]['quantizer'](latent[b]) for b in 'SO']
        codes.append([v.quantized.reshape(*wave.shape[:3],-1) for v in q])
        ids.append([v.hard_ids.reshape(*wave.shape[:3]) for v in q])
        latents.append([latent[b].reshape(*wave.shape[:3],-1) for b in 'SO'])
        decoded = net.decode_ids(dict(zip('SO',[v.flatten(0,1) for v in ids[m]])))
        dec.append({b:v.cpu().numpy()*scales[m][:,None,None] for b,v in decoded.items() if b in ('S','O','sum')})
    traces = {}
    for branch in ('sum','S','O'):
        x = dec[0][branch].reshape(-1,6000).T[:steps*20]
        y = dec[1][branch].reshape(-1,300,2).transpose(1,0,2)[:steps]
        traces[branch] = _traces(log_bandpower(x),y,site)
    candidates = [i for i,v in enumerate(site['near']) if len(v)]
    representations = {}
    if candidates:
        h = min(candidates,key=lambda i: (np.linalg.norm(site['xyz'][0][site['near'][i][0]]-site['xyz'][1][i]),i))
        e = site['near'][h][0]
        for m,j in enumerate((e,h)):
            for b in range(2):
                label = ('e','h')[m]+'SO'[b]
                representations[label+'id'] = ids[m][b][0,j].cpu().numpy()
                for coord,values in [('vq',codes),('pre',latents)]:
                    representations[label+coord] = (values[m][b][0,j]@models.projection).cpu().numpy()
        representations['slots'] = (valid[0][0,e]&valid[1][0,h]).cpu().numpy()
    if typed is None:
        return traces,representations,[],[]
    hidden = torch.zeros_like(valid[1])
    hidden[:,:,5:11] = valid[1][:,:,5:11]
    masked,_ = view_codes(nets[1],masked_wave(raw[1],valid[1]&~hidden,1))
    dcode = dvalid = None
    if donor is not None:
        draw,dmask,*_ = models.tensors(donor,site,gain)
        dcode,_ = view_codes(nets[0],masked_wave(draw[0],dmask[0],0))
        dvalid = dmask[0]
        if not torch.equal(valid[0],dvalid):
            dcode=None  # retain identical source support for all four comparator arms
    ctx,att = [], []
    for family,reader in [('native',models.native.get(key)),('typed',typed)]:
        if reader is None:
            continue
        panel = models.panels.get(sample['task'])
        if family=='typed':
            if panel is None or any(not set(n)<=set(s) for n,s in zip(panel,site['names'])):
                continue
            ei,hi = [[s.index(n) for n in names] for s,names in zip(site['names'],panel)]
            if not (valid[0][:,ei].all() and valid[1][:,hi].all()):
                continue
        for arm in ('paired','donor_eeg','hb_only','distant_eeg'):
            if arm=='donor_eeg' and dcode is None:
                continue
            source = dcode if arm=='donor_eeg' else codes[0]
            sv = dvalid if arm=='donor_eeg' else valid[0]
            trace = {}
            if family=='native':
                edges = cross_edges(xyz,[sv,valid[1]],reader.count,reader.radius,arm=='distant_eeg')
                # Score the same geometry-supported targets in all arms.
                mask = hidden & edges[1].any(-1)[...,None]
                z = reader.encode_target([source,masked],xyz,xy,[sv,valid[1]],hidden,1,
                    cross=arm!='hb_only',trace=trace if arm=='paired' else None,cross_neighbors=edges)
                logits = [reader.output[2+b](z[b]) for b in range(2)]
                target = ids[1]
            else:
                src = list(ei)
                if arm=='distant_eeg':
                    far = site['far']
                    if any(not len(far[j]) for j in hi):
                        continue
                    src = [int(far[j][0]) for j in hi]
                if not sv[:,src].all():
                    continue
                mask = hidden[:,hi]
                coords = torch.stack((xy[0][:,src],xy[1][:,hi]),1)
                out = reader([v[:,src] for v in source],[v[:,hi] for v in masked],coords,mask,1,
                             [] if arm=='hb_only' else [0,1],'joint',inspect=arm=='paired')
                logits,trace = out if arm=='paired' else (out,{})
                target = [v[:,hi] for v in ids[1]]
            if arm=='paired':
                preferred=_preferred_lag(trace,family=='native')
                if family=='native':
                    all_dist=torch.cdist(xyz[1].nan_to_num(),xyz[0].nan_to_num())
                    distance=all_dist.gather(-1,edges[0]).masked_fill(~edges[1],torch.inf).amin(-1)
                else:
                    distance=(xyz[1][:,hi]-xyz[0][:,ei]).norm(dim=-1)
            ctx.extend(dict(family=family,arm=arm,**r) for r in _context_scores(
                logits,target,nets,mask,preferred,distance,site['radius']))
            if arm=='paired' and mask.any():
                att.extend(dict(family=family,**r) for r in _attention(trace,mask,family=='native',reader))
    return traces,representations,ctx,att


def network_metrics(wave,power,hb,site,seed):
    """One unique native EEG electrode per matched Hb site, in stable nearest-distance order."""
    candidates = sorted((np.linalg.norm(site['xyz'][1][i]-site['xyz'][0][v[0]]),i,v[0])
                        for i,v in enumerate(site['near']) if len(v))
    h,e = [],[]
    for _,i,j in candidates:
        if j not in e:
            h.append(i)
            e.append(j)
    rows = []
    if len(e)<3:
        return rows
    for b,band in enumerate(BANDS):
        with np.errstate(invalid='ignore',divide='ignore'):
            envelope = np.corrcoef(power[:,e,b].T)
        matrices = (envelope,nvc.compute_band_wpli(wave[:,e],200,band))
        for kind,matrix in zip(('envelope','wPLI'),matrices):
            for a in range(2):
                with np.errstate(invalid='ignore',divide='ignore'):
                    other = np.corrcoef(hb[:,h,a].T)
                idx = np.triu_indices(len(h),1)
                if not np.isfinite(matrix[idx]).all() or not np.isfinite(other[idx]).all():
                    continue
                res = nvc.compute_network_correspondence(matrix,other,seed,n_perms=99)
                rows.append(dict(kind=kind,band=BAND_NAMES[b],axis=AXES[a],**res))
    return rows


def _quality_seconds(v,rate):
    """Complete one-second blocks, rejecting flat sites and robust transient outliers."""
    blocks = v[:len(v)//rate*rate].reshape(-1,rate,v.shape[-1])
    amplitude = np.ptp(blocks,axis=1)
    med = np.median(amplitude,axis=0)
    mad = np.median(np.abs(amplitude-med),axis=0)
    return ((amplitude>0)&np.isfinite(amplitude)&(amplitude<=med+8*np.maximum(mad,med*.01))).all(1)


def continuous_segments(rec,entry,events,seed):
    """M5 goes from record clocks to contiguous valid runs; no event-window concatenation."""
    shape = rec.manifest['array_shapes']
    seconds = min(shape['eeg'][0]/200,shape['fnirs'][0]/10)
    summary = dict(record_seconds=seconds,eligible_segments=0,wpc_segments=0,segments=[])
    if seconds<300:
        return dict(**summary,reason='record shorter than 300 s')
    anchors = defaultdict(list)
    for ev in events:
        if ev.get('eeg_time_ms') is not None and ev.get('fnirs_time_ms') is not None:
            meta = ev.get('metadata',{})
            key = json.dumps(meta.get('alignment_support_ms',{}),sort_keys=True)
            anchors[key].append((ev['eeg_time_ms']/1000,ev['fnirs_time_ms']/1000))
    blocks = []
    for pairs in anchors.values():
        a = np.unique(pairs,axis=0)
        if len(a)>1 and np.all(np.diff(a[:,0])>0) and np.all(np.diff(a[:,1])>0) and np.ptp(a[:,0])>=300:
            blocks.append(a)
    if not blocks:
        return dict(**summary,reason='insufficient continuous verified clock support')
    arrays = CleanPhysiologyCacheIndex.load_record_arrays(rec,('eeg','eeg_supported_channels'))
    eeg = arrays['eeg'][:,arrays['eeg_supported_channels']]
    view = load_cached_fnirs_record(ROOT,rec)
    h = view['values'][:,view['valid_mask'][0].all(1)]
    if not eeg.size or not h.size:
        return dict(**summary,reason='no supported modality pair')
    opp = (h[...,0]-h[...,1])/np.sqrt(2)
    clean_e,clean_h = _quality_seconds(eeg,200),_quality_seconds(opp,10)
    for anchors in blocks:
        ticks = np.arange(max(0,int(np.ceil(anchors[0,0]))),min(len(clean_e),int(anchors[-1,0])))
        clocks = np.interp(ticks,anchors[:,0],anchors[:,1])
        hh = np.floor(clocks).astype(int)
        good = (hh>=0)&(hh+1<len(clean_h))
        ii = np.flatnonzero(good)
        good[ii] &= clean_e[ticks[ii]] & clean_h[hh[ii]] & clean_h[hh[ii]+1]
        native = entry['native_group'].split('|',2)[2]
        for j in np.flatnonzero(good):
            if paired_window_excluded(entry['dataset'],entry['split'],entry['subject'],native,ticks[j],clocks[j],1):
                good[j]=False
        starts = np.flatnonzero(np.diff(np.r_[False,good,False].astype(int))==1)
        stops = np.flatnonzero(np.diff(np.r_[False,good,False].astype(int))==-1)
        for a,b in zip(starts,stops):
            if b-a<300:
                continue
            start,stop = ticks[a],ticks[b-1]+1
            neural = eeg_band_power(eeg[start*200:stop*200],[(8,13)]).mean(1)[:,0]**.5
            t = np.interp(start+np.arange(len(neural))/10,anchors[:,0],anchors[:,1])
            vascular = np.interp(t,view['time_s'],opp.mean(1))
            item = dict(eeg_start_s=start,seconds=stop-start,pac=nvc.compute_pac_mi(vascular,neural,10,rng=seed))
            stable = all(np.ptp([w.mean() for w in np.array_split(v,3)]) < v.std()
                         and max(w.std() for w in np.array_split(v,3)) < 2*min(w.std() for w in np.array_split(v,3))
                         for v in (neural,vascular))
            item['te'] = nvc.compute_binned_transfer_entropy(neural,vascular,10,rng=seed) if stable else None
            if stop-start>=1200:
                item['wpc'] = nvc.wavelet_phase_coherence(neural,vascular,10)
                summary['wpc_segments']+=1
            summary['segments'].append(item)
    summary['eligible_segments'] = len(summary['segments'])
    summary['reason'] = 'eligible' if summary['segments'] else 'no continuous 300 s interval passed clock, support and QC'
    return summary


def make_jobs(readers,mode,cfg):
    jobs = []
    for split,public in readers.items():
        for ds,members in public.subjects.items():
            selected = sorted(members)
            if mode=='smoke':
                selected = selected[:cfg['smoke']['subjects_per_dataset_split']]
            for sub in selected:
                budget = Counter()
                for key,r in sorted(public.records.items()):
                    if (r['dataset'],r['subject'])!=(ds,sub):
                        continue
                    indices = public.indices[key]
                    if mode=='smoke' and indices:
                        task = public.reader.samples[indices[0]]['task']
                        cap = cfg['smoke']['max_windows_per_subject_task']-budget[task]
                        if cap<=0:
                            continue
                        # Span the record so repeated conditions can supply disjoint donor windows.
                        take = np.linspace(0,len(indices)-1,min(cap,len(indices)),dtype=int)
                        indices = [indices[j] for j in take]
                        budget[task]+=len(indices)
                    jobs.append((split,key,indices))
    return jobs


def record_audit(cfg,public,measurement,models,job,folder):
    """One immutable result shard per public record. The completion marker is written last."""
    started = time.monotonic()
    split,key,indices = job
    entry = public.records[key]
    public.check(entry)
    rec = measurement.records_by_join_key[key][0]
    if rec.join_key!=key or rec.npz_path.resolve()!=(ROOT/cfg['data']['measurement']/'records'/
            entry['dataset']/entry['subject']/entry['record']).resolve():
        raise ValueError('unverified measurement record')
    folder.mkdir(parents=True,exist_ok=True)
    rows = [public.reader.samples[i] for i in indices]
    events = measurement.events_by_join_key.get(key,[])
    reports = measurement.reports_by_join_key.get(key,[])
    from src.data.event_alignment import ADMISSIBLE_ALIGNMENT_CASES
    aligned = reports and all(r['alignment_case'] in ADMISSIBLE_ALIGNMENT_CASES and r['label_sequence_match'] is not False for r in reports)
    m5 = continuous_segments(rec,entry,events if aligned else [],cfg['audit']['seed'])
    # Condition means in native voltage, before power. Records never share a mean.
    sums,counts = {},Counter()
    for i,r in zip(indices,rows):
        if r['dataset']!='refed':
            sample = public[i]
            cond = r['condition']
            if cond not in sums:
                sums[cond] = np.zeros_like(sample['eeg'])
            sums[cond] += sample['eeg']
            counts[cond]+=1
    donors = _donors(rows)
    eog = None
    if rows and entry['dataset']=='simultaneous_eeg_nirs':
        source = load_native_eeg_record(ROOT,rec)
        if source.auxiliary_values is not None:
            eog = (source.auxiliary_values,source.sample_rate_hz)
        del source
    arrays,meta,context,attention,netrows = {},[],[],[],[]
    def put(name,idx,value):
        if name not in arrays:
            shape = (len(rows),)+value.shape
            arrays[name] = np.full(shape,-1 if value.dtype.kind in 'iub' else np.nan,
                                   dtype='i4' if value.dtype.kind in 'iub' else 'f4')
        arrays[name][idx]=value
    for j,(i,row) in enumerate(zip(indices,rows)):
        s = public[i]
        site = layout(s,cfg['audit'])
        n = _valid_prefix(s,site)
        item = {k:row.get(k) for k in ('id','dataset','split','task','subject','record','dependency_id','eeg_start_s','hb_start_s','duration_s','condition')}
        item.update(condition=item['condition'] or 'video',valid_steps=n,hb_unit=s['unit']['fnirs'],
                    eeg_unit=s['unit']['eeg'],sites=sum(bool(len(v)) for v in site['near']),
                    total_sites=len(site['near']),donor_id=rows[donors[j]]['id'] if j in donors else None,
                    stage2_status='unavailable',status='unavailable',visual_inverse_factor=1.)
        meta.append(item)
        if n<5 or not item['sites']:
            item['reason']='insufficient observed support or matched geometry'
            continue
        wave = s['eeg'][:,:20*n].T
        if not np.isfinite(wave[:,site['elive']]).all():
            item['reason']='nonfinite supported EEG'
            continue
        power = log_bandpower(wave)
        hb = s['fnirs'][site['hi'],:n].transpose(2,0,1)
        if not np.isfinite(hb[:,site['hlive']]).all():
            item['reason']='nonfinite supported Hb'
            continue
        if row['dataset']=='visual_cognitive_motivation':
            norm = json.loads((ROOT/cfg['data']['measurement']/'normalization'/(row['subject']+'.json')).read_text())
            item['visual_inverse_factor'] = norm['inverse_factor']
        def store_trace(name,x):
            pad = np.full((round(row['duration_s']*10),7),np.nan,'f')
            pad[:n] = x
            put(name,j,pad)
        for label,kwargs in [('raw',{}),('nearest',dict(nearest=True)),('distant',dict(neighbors_key='far')),
                             ('left',dict(region='left')),('right',dict(region='right'))]:
            store_trace(label,_traces(power,hb,site,**kwargs))
        if row.get('condition') in sums and counts[row['condition']]>1:
            evoked = sums[row['condition']][:,:20*n].T/counts[row['condition']]
            for label,v in [('evoked',evoked),('induced',wave-evoked)]:
                store_trace(label,_traces(log_bandpower(v),hb,site))
        if eog is not None:
            x,rate = eog
            a = round(row['eeg_start_s']*rate)
            seg = x[a:a+round(n*rate/10)]
            if len(seg)>=n and len(seg)%n==0:
                aux = np.sqrt(np.mean(seg.reshape(n,-1,x.shape[-1])**2,axis=(1,2)))
                buf=np.full(round(row['duration_s']*10),np.nan)
                buf[:n]=aux
                put('eog',j,buf)
                item['eog_rms']=float(np.sqrt(np.mean(aux**2)))
        item['common_sd']=float(((hb[...,0]+hb[...,1])/np.sqrt(2))[:,site['hlive']].mean(1).std())
        item['status']='completed'
        for rr in network_metrics(wave,power,hb,site,cfg['audit']['seed']):
            netrows.append(dict(ix=j,**rr))
        if row['duration_s']!=30 or n<20:
            item['model_reason']='requires 15 native 2-second slots; fewer than one observed slot or DSR'
            continue
        donor = public[indices[donors[j]]] if j in donors else None
        for name in models.bundles:
            traces,rep,ctx,att = inspect_model(models,name,s,donor,site,n)
            for b,v in traces.items():
                store_trace(name+'_'+b,v)
            for k,v in rep.items():
                put(name+'_'+k,j,v)
            for target,entries in [(context,ctx),(attention,att)]:
                target.extend(dict(ix=j,model=name,cohort=models.cohort(name,row),**r) for r in entries)
        item['stage2_status']='completed'
    if arrays:
        save_npz_atomic(folder/'features.npz',**arrays)
    for name,entries in [('masked_context',context),('attention',attention),('network',netrows)]:
        if entries:
            atomic_text(folder/(name+'.csv'),pd.DataFrame(entries).to_csv(index=False))
    write_json(folder/'record.json',dict(split=split,key=key,planned=public.planned[key],
               admitted=[public.reader.samples[i]['id'] for i in public.indices[key]],events=meta,m5=m5,
               seconds=time.monotonic()-started,peak_gpu_mib=torch.cuda.max_memory_allocated(models.device)/2**20
               if models.device.type=='cuda' else 0))



def complete_masked_context(cfg,public,models,job,folder):
    """Resume the context table independently of completed M1–M5 and P1/P2 shards."""
    _,_,indices=job
    rows=[public.reader.samples[i] for i in indices]
    donors=_donors(rows)
    contexts=[]
    receipt=json.loads((folder/'record.json').read_text())
    if [r['id'] for r in receipt['events']] != [r['id'] for r in rows]:
        raise ValueError('context resume population differs from measured record')
    for j,r in enumerate(receipt['events']):
        if r['stage2_status']!='completed':
            continue
        s=public[indices[j]]
        site=layout(s,cfg['audit'])
        donor=public[indices[donors[j]]] if j in donors else None
        for key,(_,reader,_) in models.bundles.items():
            if reader is not None:
                _,_,ctx,_=inspect_model(models,key,s,donor,site,r['valid_steps'])
                contexts.extend(dict(ix=j,model=key,cohort=models.cohort(key,rows[j]),**v) for v in ctx)
    if contexts:
        atomic_text(folder/'masked_context.csv',pd.DataFrame(contexts).to_csv(index=False))


def independent_indices(meta,available):
    """For donor inference, take first mutually disjoint complete windows per record/condition."""
    accepted, blocks = [],[]
    live = meta.loc[available]
    for _,g in live.groupby(['split','subject','record','condition'],sort=False):
        kept = []
        end_e=end_h=-np.inf
        for row in g.sort_values('eeg_start_s').itertuples():
            if row.eeg_start_s+1e-7>=end_e and row.hb_start_s+1e-7>=end_h:
                kept.append(row.Index)
                end_e,end_h = row.eeg_start_s+row.duration_s,row.hb_start_s+row.duration_s
        if len(kept)>=2:
            blocks.append(np.arange(len(accepted),len(accepted)+len(kept)))
            accepted.extend(kept)
    return np.asarray(accepted,int),blocks


def _cross(A,B):
    return np.einsum('nti,ntj->ij',A,B,optimize=True)


def _augment(a):
    return np.concatenate((np.ones((*a.shape[:2],1)),a),axis=-1)


def _fit_gram(G,xy,reg):
    count=G[0,0]
    scale=np.maximum(G.diagonal()[1:] - G[0,1:]**2/count,count*1e-12)
    return np.linalg.solve(G+np.diag(np.r_[0.,reg*scale]),xy)


def _design(x,y,kind):
    if kind=='hrf_glm':
        h,d=nvc.canonical_double_gamma_hrf(10)
        ex=np.concatenate([signal.fftconvolve(x,k[None,:,None],axes=1)[:,:x.shape[1]] for k in (h,d)],-1)
        start=len(h)-1
    else:
        lags = [0,20,40,60,80,100,120] if kind=='fir' else [0,1,2,3]
        start=max(lags)
        times=np.arange(start,x.shape[1])
        ex=np.concatenate([x[:,times-k] for k in lags],axis=-1)
    if kind=='hrf_glm':
        ex=ex[:,start:]
    times=np.arange(start,y.shape[1])
    ar=np.concatenate((y[:,times-1],y[:,times-2]),-1)
    return ex,ar,y[:,times]


def _score_design(x,y,meta,kind,perms,seed,*,nuisance=None):
    """One train-only fit per held subject; all arms use exactly the same rows.

    The conditional null freezes the training-only paired model and tests new
    donor rotations on the held subject. The donor baseline is separately fit.
    """
    valid=np.isfinite(x).all((1,2))&np.isfinite(y).all((1,2))
    if nuisance is not None:
        valid &= np.isfinite(nuisance).all((1,2))
    pop={}
    for (split,sub),g in meta.groupby(['split','subject'],sort=False):
        ix,blocks=independent_indices(meta,np.intersect1d(np.flatnonzero(valid),g.index))
        if len(ix)<2:
            continue
        ex,ar,t=_design(x[ix].astype(float),y[ix].astype(float),kind)
        if nuisance is not None:
            ar=np.concatenate((ar,nuisance[ix][:,-ar.shape[1]:]),axis=-1)
        gen=np.random.default_rng(seed)
        donor=nvc._swap(blocks,gen)
        ds=[_augment(ar),_augment(np.concatenate((ar,ex),-1)),_augment(np.concatenate((ar,ex[donor]),-1))]
        pop[split,sub]=dict(gram=[_cross(a,a) for a in ds],xy=[_cross(a,t) for a in ds],
                           ar=ar,ex=ex,t=t,donor=donor,blocks=blocks,idx=ix)
    tr=[k for k in pop if k[0]=='train']
    if not tr:
        return []
    total_g=[sum(pop[k]['gram'][j] for k in tr) for j in range(3)]
    total_xy=[sum(pop[k]['xy'][j] for k in tr) for j in range(3)]
    rows=[]
    for key,v in pop.items():
        train=key[0]=='train'
        ntrain=len(tr)-int(train)
        if ntrain<1:
            continue
        betas=[_fit_gram(total_g[j]-(v['gram'][j] if train else 0),
                         total_xy[j]-(v['xy'][j] if train else 0),1e-8 if kind=='hrf_glm' else .01)
               for j in range(3)]
        ar,ex,t=v['ar'],v['ex'],v['t']
        var=np.var(t,axis=(0,1))
        if np.any(var<1e-20):
            continue
        a=_augment(ar)
        na=a.shape[-1]
        pa=a@betas[0]
        base=a@betas[1][:na]
        increment=ex@betas[1][na:]
        pdonor=a@betas[2][:na]+ex[v['donor']]@betas[2][na:]
        def r2(pred):
            return float((1-np.mean((t-pred)**2,axis=(0,1))/var).mean())
        ra,rp,rd=[r2(z) for z in (pa,base+increment,pdonor)]
        # Pairwise SSE cost within exchangeability blocks; permutation then costs O(trials).
        reduction=np.zeros((perms,len(var)))
        gen=np.random.default_rng(seed)
        for block in (v['blocks'] if perms else []):
            u=(t-base)[block]
            z=increment[block]
            cost=np.stack([np.square(u-z[np.roll(np.arange(len(z)),k)]).sum((0,1))
                           for k in range(len(block))])
            reduction+=cost[gen.integers(len(cost),size=perms)]
        null=(1-reduction/(t.shape[0]*t.shape[1]*var)).mean(-1)
        sd_train=np.sqrt(np.maximum(1e-30,np.concatenate([pop[k]['t'].reshape(-1,t.shape[-1])
                       for k in tr if k!=key]).var(0)))
        rows.append(dict(split=key[0],subject=key[1],estimator=kind,events=len(t),training_subjects=ntrain,
                         r2_ar=ra,r2_paired=rp,r2_donor=rd,delta_ar=rp-ra,delta_donor=rp-rd,
                         nrmse=float((np.sqrt(((t-base-increment)**2).mean((0,1)))/sd_train).mean()),
                         permutation_p=nvc._pvalue(rp-1e-12,null) if perms else np.nan))
    return rows



def _matched_raw_endpoint(candidate,reference,hb,meta,kind,common,eog,seed):
    """Comparable candidate and raw alpha models predict the very same measured opposite-color Hb."""
    if not (meta.split=='validation').any():
        return []
    good=np.isfinite(candidate).all((1,2))&np.isfinite(reference).all((1,2))
    raw=reference.copy()
    raw[~good]=np.nan
    target=hb.copy()
    target[~good]=np.nan
    pred=pd.DataFrame(_score_design(candidate,target,meta,kind,0,seed))
    base=pd.DataFrame(_score_design(raw,target,meta,kind,0,seed))
    if pred.empty or base.empty:
        return []
    pred=pred[pred.split=='validation'].merge(base[['split','subject','r2_paired']],on=['split','subject'],
                                              suffixes=('','_raw'),validate='one_to_one')
    pred['raw_gain']=pred.r2_paired-pred.r2_paired_raw
    for field,nuisance in [('common_adjusted_gain',common),('eog_adjusted_gain',eog)]:
        if nuisance is None:
            continue
        result=pd.DataFrame(_score_design(candidate,target,meta,kind,0,seed,nuisance=nuisance))
        if len(result):
            result[field]=np.minimum(result.delta_ar,result.delta_donor)
            pred=pred.merge(result[['subject','split',field]],on=['subject','split'],how='left')
    return pred.to_dict('records')


def _canonical_coefficients(gram,width):
    """First pair of canonical weights on training-fold covariance only."""
    cov=gram[1:,1:]/gram[0,0]-np.outer(gram[0,1:],gram[0,1:])/gram[0,0]**2
    sd=np.maximum(np.sqrt(np.maximum(cov.diagonal(),0)),1e-8)
    corr=cov/sd[:,None]/sd[None,:]
    def whiten(v):
        eig,vec=np.linalg.eigh(v)
        return (vec/np.sqrt(np.maximum(eig,0)+.01))@vec.T
    a,b=whiten(corr[:width,:width]),whiten(corr[width:,width:])
    u,_,vt=np.linalg.svd(a@corr[:width,width:]@b,full_matrices=False)
    return (a@u[:,0])/sd[:width], (b@vt[0])/sd[width:]


def _tcca_cv(x,y,meta,lags,perms,seed,*,refit_null=False):
    valid=np.isfinite(x).all((1,2))&np.isfinite(y).all((1,2))
    pop={}
    times=np.arange(max(lags),x.shape[1])
    for key,sub in meta.groupby(['split','subject']):
        ix,blocks=independent_indices(meta,np.intersect1d(sub.index,np.flatnonzero(valid)))
        if not len(ix):
            continue
        e=nvc._embed(x[ix],times,np.array(lags)).astype(float)
        h=y[ix][:,times].astype(float)
        joined=_augment(np.concatenate((e,h),axis=-1))
        pop[key]=(e,h,blocks,_cross(joined,joined),ix)
    train={k:v for k,v in pop.items() if k[0]=='train'}
    if not train:
        return []
    total=sum(v[3] for v in train.values())
    coefficients={}
    observed={}
    for key,(e,h,blocks,g,ix) in pop.items():
        gram=total-(g if key in train else 0)
        if gram[0,0]>=3:
            a,b=_canonical_coefficients(gram,e.shape[-1])
            coefficients[key]=a,b
            observed[key]=float(nvc._correlations((e@a).ravel(),(h@b).ravel()))
    gen=np.random.default_rng(seed)
    null={k:[[],[]] for k in coefficients}
    for _ in range(perms):
        for method in (0,1):
            designs={}
            for key,(e,h,blocks,g,ix) in pop.items():
                if method==0:
                    index=np.arange(len(e))
                    for block in blocks:
                        index[block]=gen.permutation(block)
                    designs[key]=e[index]
                else:
                    steps=gen.integers(0,x.shape[1],size=(len(ix),1))
                    source=x[ix][np.arange(len(ix))[:,None],(np.arange(x.shape[1])-steps)%x.shape[1]]
                    designs[key]=nvc._embed(source,times,np.array(lags))
            if refit_null:
                grams={}
                for key in train:
                    v=_augment(np.concatenate((designs[key],pop[key][1]),-1))
                    grams[key]=_cross(v,v)
                null_total=sum(grams.values())
            for key,(a,b) in coefficients.items():
                if refit_null:
                    a,b=_canonical_coefficients(null_total-grams.get(key,0),designs[key].shape[-1])
                r=nvc._correlations((designs[key]@a).ravel(),(pop[key][1]@b).ravel())
                null[key][method].append(r)
    return [dict(split=k[0],subject=k[1],events=len(pop[k][4]),canonical_r=r,
                 donor_p=nvc._pvalue(r-1e-12,null[k][0]),shift_p=nvc._pvalue(r-1e-12,null[k][1]))
            for k,r in observed.items()]


def _profiles(timeseries):
    """Vectorized per-trial finite-overlap r for every band/axis, equal trial weights."""
    x=timeseries[:,:,:5].astype(float)
    h=timeseries[:,:,5:].astype(float)
    opp,com=nvc.decompose_hb_color_axes(h[...,0],h[...,1])
    y=np.concatenate((h,opp[...,None],com[...,None]),axis=-1)
    curves=np.full((len(x),5,4,41),np.nan,'f')
    for k,lag in enumerate(range(-80,121,5)):
        if x.shape[1]-abs(lag)<3:
            continue
        a,b=nvc._lag_pair(x.transpose(0,2,1),y.transpose(0,2,1),lag)
        use=np.isfinite(a).all(1)&np.isfinite(b).all(1)
        n=use.sum(1)
        a,b=np.where(use[:,None],a,0),np.where(use[:,None],b,0)
        a=np.where(use[:,None],a-a.sum(2,keepdims=True)/np.maximum(n,1)[:,None,None],0)
        b=np.where(use[:,None],b-b.sum(2,keepdims=True)/np.maximum(n,1)[:,None,None],0)
        den=np.linalg.norm(a,axis=2)[:,:,None]*np.linalg.norm(b,axis=2)[:,None,:]
        curves[:,:,:,k]=np.divide(a@b.transpose(0,2,1),den,out=np.full(den.shape,np.nan),where=(den>0)&(n[:,None,None]>=3))
    return curves,y


def _mean(a,axis=0):
    n=np.isfinite(a).sum(axis=axis)
    return np.divide(np.nansum(a,axis=axis),n,out=np.full(n.shape,np.nan),where=n>0)


def _amplitude(a):
    mean=_mean(a,axis=1)
    return np.sqrt(_mean((a-mean[:,None])**2,axis=1))


def _profile_dict(curve):
    return dict(lags_s=np.arange(-8,12.1,.5),correlation=curve)


def analyze_task(folder,shards,task,cfg):
    """One task, shared event IDs for raw/decoded/latent/context denominators."""
    ds=shards[0][1]['key'].split('|')[0]
    dest=folder/'tasks'/ds/task
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').is_file() and json.loads((dest/'complete.json').read_text()).get('analysis_schema')=='nvc_v2_matched_profiles':
        return
    chunks,metadata=defaultdict(list),[]
    context,attention,networks=[],[],[]
    offset=0
    for path,record in shards:
        events=pd.DataFrame(record['events'])
        sel=events.index[events.task.eq(task)&events.status.eq('completed')].to_numpy()
        if not len(sel):
            continue
        sub=events.loc[sel].copy()
        sub['global_ix']=np.arange(offset,offset+len(sub))
        for label,target in [('masked_context',context),('attention',attention),('network',networks)]:
            if (path/(label+'.csv')).is_file():
                table=pd.read_csv(path/(label+'.csv')).merge(sub,left_on='ix',right_index=True,validate='many_to_one')
                target.append(table)
        with np.load(path/'features.npz',allow_pickle=False) as data:
            for name in data.files:
                chunks[name].append((offset,data[name][sel]))
        offset+=len(sub)
        metadata.extend(sub.to_dict('records'))
    if not metadata:
        write_json(dest/'complete.json',dict(analysis_schema='nvc_v2_matched_profiles',task=task,completed=0))
        return
    meta=pd.DataFrame(metadata)
    def field(name):
        parts=chunks[name]
        shape=parts[0][1].shape[1:]
        value=np.full((len(meta),)+shape,np.nan,'f')
        for start,v in parts:
            value[start:start+len(v)]=v
        return value
    raw=field('raw')
    models=['joint17','joint43','independent17','aligned']
    stages=['raw','evoked','induced','nearest','distant','left','right']+[m+'_'+b for m in models for b in ('sum','S','O')]
    comparable=[]
    raw_profiles={}
    raw_curves=None
    profiles,preserve,regression,canonical,discrete,latent=[],[],[],[],[],[]
    groups=list(meta.groupby(['split','subject'],sort=False).indices.items())
    perm,seed=cfg['audit']['permutations'],cfg['audit']['seed']
    for view in stages:
        if view not in chunks:
            continue
        v=field(view)
        curves,y=_profiles(v)
        if view=='raw':
            raw_curves=curves
        for (split,subject),ix in groups:
            for condition,subix in [('ALL',ix)]+[(c,ix[meta.condition.iloc[ix].values==c]) for c in meta.condition.iloc[ix].unique()]:
                curve=_mean(curves[subix])
                supports=np.isfinite(curves[subix]).any(-1).sum(0)
                for band,bname in enumerate(BAND_NAMES):
                    for a,axis in enumerate(AXES):
                        values=curve[band,a]
                        if not np.isfinite(values).any():
                            continue
                        key=(split,subject,condition,bname,axis)
                        peak=np.nanargmax(abs(values))
                        row=dict(split=split,subject=subject,condition=condition,view=view,band=bname,axis=axis,
                                 events=int(supports[band,a]),signed_r=values[peak],peak_lag_s=-8+.5*peak,
                                 zero_lag_r=values[16],eeg_amp=_mean(_amplitude(v[subix,:,band])),
                                 hb_amp=_mean(_amplitude(y[subix,:,a])*meta.visual_inverse_factor.iloc[subix].values))
                        if view=='raw':
                            raw_profiles[key]=values.copy()
                        if '_' in view and key in raw_profiles:
                            matched=_mean(np.where(np.isfinite(curves[subix,band,a]),raw_curves[subix,band,a],np.nan))
                            metrics=nvc.compute_nvc_preservation_metrics(_profile_dict(matched),_profile_dict(values))
                            preserve.append(dict(**row,**metrics))
                        profiles.append(dict(**row,**{f'r_{k-16:+d}':z for k,z in enumerate(values)}))
        if '_' in view and task!='dsr':
            opp,common=nvc.decompose_hb_color_axes(raw[:,:,5:6],raw[:,:,6:7])
            eog=field('eog')[:,:,None] if 'eog' in chunks else None
            comparable.extend(dict(candidate='P1',view=view,**r) for r in _matched_raw_endpoint(
                v[:,:,2:3],raw[:,:,2:3],opp,meta,'fir',common,eog,seed))
        if task=='dsr' or view not in ['raw']+[m+'_'+b for m in models for b in ('sum','S','O')]:
            continue
        for axis in ('opp','com'):
            a=AXES.index(axis)
            for method in ('fir','hrf_glm'):
                rows=_score_design(v[:,:,2:3],y[:,:,a:a+1],meta,method,perm,seed)
                regression.extend(dict(view=view,band='alpha',axis=axis,**r) for r in rows)
        if view=='raw' and 'left' in chunks and 'right' in chunks:
            left,right=field('left'),field('right')
            e=np.concatenate((left[:,:,:5],right[:,:,:5]),-1)
            h=np.concatenate((left[:,:,5:],right[:,:,5:]),-1)
            canonical=_tcca_cv(e,h,meta,[0,20,40,60],perm,seed,refit_null=True)
    for m in models:
        if m+'_slots' not in chunks:
            continue
        complete=(field(m+'_slots')==1).all(1)
        for e in 'SO':
            for h in 'SO':
                pair=e+'-'+h
                eid,hid=field(m+'_e'+e+'id'),field(m+'_h'+h+'id')
                for (split,s),idx in groups:
                    ix,blocks=independent_indices(meta,np.intersect1d(idx,np.flatnonzero(complete)))
                    if len(ix)<2:
                        continue
                    strata=np.empty(len(ix),int)
                    for j,bl in enumerate(blocks):
                        strata[bl]=j
                    out=nvc.compute_lagged_discrete_mi(eid[ix].astype(int),hid[ix].astype(int),range(-4,7),seed,perm,groups=strata,randomization_test=True)
                    for j,k in enumerate(out['lag_steps']):
                        discrete.append(dict(model=m,path=pair,split=split,subject=s,events=len(ix),lag_s=2*k,
                            mi=out['mi_bits'][j],excess_mi=out['excess_mi_bits'][j],maxlag_p=out['randomization_p']))
                for space in ('vq','pre'):
                    x,y=field(m+'_e'+e+space),field(m+'_h'+h+space)
                    x[~complete]=np.nan
                    # A branch-pure EEG readout is shared across the two candidate Hb branches.
                    if h=='S':
                        pooled=raw.reshape(len(meta),15,20,7).mean(2)
                        opp,common=nvc.decompose_hb_color_axes(pooled[:,:,5:6],pooled[:,:,6:7])
                        eog=field('eog').reshape(len(meta),15,20).mean(2)[:,:,None] if 'eog' in chunks else None
                        comparable.extend(dict(candidate='P2',view=m+'_'+e+'_'+space,**r)
                            for r in _matched_raw_endpoint(x,pooled[:,:,2:3],opp,meta,'latent_ridge',common,eog,seed))
                    for r in _score_design(x,y,meta,'latent_ridge',perm,seed):
                        latent.append(dict(model=m,path=pair,space=space,**r))
                    for r in _tcca_cv(x,y,meta,[0,1,2,3],perm,seed):
                        latent.append(dict(model=m,path=pair,space=space,estimator='latent_tcca',**r))
    tables=dict(comparable=pd.DataFrame(comparable),profiles=pd.DataFrame(profiles),preservation=pd.DataFrame(preserve),regression=pd.DataFrame(regression),
                tcca=pd.DataFrame(canonical),discrete=pd.DataFrame(discrete),latent=pd.DataFrame(latent))
    if networks:
        tables['network']=pd.concat(networks).groupby(['split','subject','band','axis','kind']).agg(
            events=('id','nunique'),rho=('spearman_r','mean'),median_event_mantel_p=('permutation_p','median')).reset_index()
    if context:
        table=pd.concat(context)
        if 'distance_bin' in table:
            strat=table[table.target_slot==-1]
            if len(strat):
                sk=['model','family','cohort','split','subject','branch','paired_peak_lag_s','distance_bin']
                ww=strat.pivot_table(index=sk+['id','n'],columns='arm',values=['nll','vector_mse']).dropna().reset_index()
                ww.columns=['_'.join(col).strip('_') for col in ww.columns]
                if len(ww) and all('nll_'+arm in ww for arm in ('paired','hb_only','distant_eeg','donor_eeg')):
                    vals=[k for k in ww if k.startswith(('nll_','vector_mse_'))]
                    avg=ww.groupby(sk)[vals].mean().reset_index()
                    avg['events']=ww.groupby(sk).id.nunique().values
                    avg['masked_targets']=ww.groupby(sk).n.sum().values
                    tables['context_lag_distance']=avg
            table=table[table.target_slot>=0]
        keys=['model','family','cohort','split','subject','branch','target_slot']
        # Pair *the same event, masked branch and slot* across all four controls.
        ix=keys+['id','n']
        wide=table.pivot_table(index=ix,columns='arm',values=['nll','vector_mse']).dropna().reset_index()
        wide.columns=['_'.join(x).strip('_') for x in wide.columns]
        arms=('paired','donor_eeg','hb_only','distant_eeg')
        if all('nll_'+k in wide for k in arms) and len(wide):
            wide=wide.merge(meta[['id','common_sd']+(['eog_rms'] if 'eog_rms' in meta else [])],on='id')
            metrics=['nll_'+k for k in arms]+['vector_mse_'+k for k in arms]
            frames=[]
            for stratum,col in [('all',None),('low_common','common_sd'),('low_eog','eog_rms')]:
                if col and col not in wide:
                    continue
                cut=meta.loc[meta.split=='train',col].median() if col else 0
                part=wide[wide[col]<=cut] if col else wide
                avg=part.groupby(keys)[metrics].mean().reset_index()
                avg['events']=part.groupby(keys).id.nunique().values
                for k in arms[1:]:
                    avg['gain_vs_'+k]=avg['nll_'+k]-avg['nll_paired']
                avg['stratum']=stratum
                frames.append(avg)
            tables['context']=pd.concat(frames)
    if attention:
        t=pd.concat(attention)
        keys=['model','family','split','subject','path','lag_s']
        tables['attention']=t.groupby(keys)[['weight','kernel','gate']].mean().reset_index()
    for name,t in tables.items():
        if len(t):
            t.insert(0,'task',task) if 'task' not in t else None
            t.insert(0,'dataset',ds) if 'dataset' not in t else None
            atomic_text(dest/(name+'.csv'),t.to_csv(index=False))
    write_json(dest/'complete.json',dict(analysis_schema='nvc_v2_matched_profiles',dataset=ds,task=task,completed=len(meta)))


def _table(paths,name):
    tables=[pd.read_csv(p/(name+'.csv'),dtype={'subject':str}) for p in paths if (p/(name+'.csv')).is_file()]
    return pd.concat(tables,ignore_index=True) if tables else pd.DataFrame()



def _subject_p(values,seed):
    """One-sided sign-flip test on independent subject increments."""
    v=np.asarray(values,float)
    if len(v)<2 or not np.isfinite(v).all():
        return np.nan
    obs=v.sum()-1e-12
    if len(v)<=15:
        signs=1-2*((np.arange(2**len(v))[:,None] >> np.arange(len(v))) & 1)
        return float(np.mean(signs@v >= obs))
    signs=np.random.default_rng(seed).choice([-1,1],(9999,len(v)))
    return nvc._pvalue(obs,signs@v)



def finish_report(out,taskdirs,shards,cfg):
    def save(name,t):
        atomic_text(out/name,t.to_csv(index=False))
    tables={name:_table(taskdirs,name) for name in ('profiles','regression','tcca','preservation','discrete','latent','context','attention','network','context_lag_distance','comparable')}
    roster_path=out/'model_cohorts.json'
    if not roster_path.exists():
        # Older smoke shards retain the same provenance in their worker receipt.
        receipt=json.loads(next(out.glob('worker_*.json')).read_text())
        write_json(roster_path,receipt['model_sources'])
    roster=json.loads(roster_path.read_text())
    for name in ('preservation','latent','discrete','attention'):
        frame=tables[name]
        if not len(frame):
            continue
        if 'model' not in frame:
            frame['model']=frame['view'].str.rsplit('_',n=1).str[0]
        fields=['model','dataset','task','split','subject']
        mapping=[]
        for key in frame[fields].drop_duplicates().itertuples(index=False):
            selected=roster[key.model]
            if key.model=='aligned':
                member=any(r['dataset']==key.dataset and str(r['subject'])==key.subject and r['split']=='train'
                           for r in selected['cohort'])
                cohort='in_cohort_train' if member else 'held_subject_validation'
            elif key.task not in selected['tasks']:
                cohort='cross_task_transfer' if any(r[0]==key.dataset for r in selected['train']) else 'cross_dataset_transfer'
            elif [key.dataset,key.subject,key.task] in selected['train']:
                cohort='in_cohort_train'
            else:
                cohort='held_subject_validation' if key.split=='validation' else 'outside_training_roster'
            mapping.append(dict(zip(fields,key),cohort=cohort))
        tables[name]=frame.merge(pd.DataFrame(mapping),on=fields,validate='many_to_one')
    profiles=tables['profiles']
    base=profiles.query("view=='raw' and condition=='ALL'").copy()
    r=tables['regression']
    if len(r):
        r['q']=r.groupby(['dataset','task','split','estimator','view'])['permutation_p'].transform(nvc.bh_fdr)
        r['detected']=(r.q<=.05)&(r.delta_ar>0)&(r.delta_donor>0)
    end=r.query("view=='raw'") if len(r) else r
    summary=base
    if len(end):
        summary=summary.merge(end,on=['dataset','task','view','band','axis','split','subject'],how='left',suffixes=('','_cv'))
    save('stage1_dataset_subject_summary.csv',summary)
    hetero=[]
    for key,g in base.groupby(['dataset','task','split','band','axis']):
        x=g.eeg_amp.to_numpy(); y=g.hb_amp.to_numpy()
        comps=nvc.summarize_within_vs_between_subject(g.subject,x,y,dict(zip(g.subject,g.signed_r)))
        curves=g[[f'r_{k:+d}' for k in range(-16,25)]].to_numpy()
        keep=np.isfinite(curves).all(0)
        p=np.nan
        if keep.any() and len(g)>=2:
            a=curves[:,keep]
            rng=np.random.default_rng(cfg['audit']['seed'])
            flips=rng.choice([-1,1],size=(999,len(g)))
            p=nvc._pvalue(abs(a.mean(0)).max(),abs(flips@a/len(g)).max(1))
        hetero.append(dict(zip(['dataset','task','split','band','axis'],key),subjects=len(g),
                           within_median=comps['within_median'],between_amplitude_r=comps['between_subject_r'],
                           median_peak_lag_s=g.peak_lag_s.median(),maxlag_subject_signflip_p=p))
    hetero=pd.DataFrame(hetero)
    hetero['maxlag_q']=hetero.groupby(['dataset','task','split']).maxlag_subject_signflip_p.transform(nvc.bh_fdr)
    save('stage1_heterogeneity_summary.csv',hetero)
    group_rows=[]
    if len(end):
        keys=['dataset','task','split','band','axis','estimator']
        for k,g in end.groupby(keys):
            pa=_subject_p(g.delta_ar,cfg['audit']['seed'])
            pdonor=_subject_p(g.delta_donor,cfg['audit']['seed'])
            group_rows.append(dict(zip(keys,k),n_subjects=len(g),delta_ar_mean=g.delta_ar.mean(),
                delta_donor_mean=g.delta_donor.mean(),p_vs_ar=pa,p_vs_donor=pdonor,p_both=np.maximum(pa,pdonor)))
        joint=pd.DataFrame(group_rows)
        joint['q_both']=joint.groupby(['dataset','task','split'])['p_both'].transform(nvc.bh_fdr)
        save('stage1_subject_inference.csv',joint)
    preserve=tables['preservation']
    if len(preserve) and len(r):
        preserve=preserve.merge(r.query("view!='raw'").assign(condition='ALL'),on=['dataset','task','split','subject','view','band','axis','condition'],
                                how='left',suffixes=('','_cv'))
    save('stage2_preservation_summary.csv',preserve)
    for name,file in [('context','stage2_context_increment'),('latent','stage2_latent'),('discrete','stage2_mi'),
                      ('network','stage1_network'),('tcca','stage1_tcca'),('context_lag_distance','stage2_context_lag_distance'),('comparable','stage2_raw_endpoint_controls')]:
        save(file+'.csv',tables[name])
    attention=tables['attention']
    if len(attention):
        groups=['dataset','task','model','family','split','subject','path']
        peaks=attention.loc[attention.groupby(groups).weight.idxmax(),groups+['lag_s']].rename(columns={'lag_s':'attention_peak_s'})
        peaks=peaks.merge(base.query("band=='alpha' and axis=='opp'")[['dataset','task','split','subject','peak_lag_s']],
                          on=['dataset','task','split','subject'],how='left')
        peaks['attention_empirical_r']=peaks.groupby(['dataset','task','model','family','split','path']).attention_peak_s.transform(
            lambda s:nvc._correlations(s.to_numpy(),peaks.loc[s.index,'peak_lag_s'].to_numpy()))
        save('stage2_attention_peaks.csv',peaks)
    gates=[]
    def gate(label,identity,metrics):
        comparable=tables['comparable']
        if len(comparable) and (label=='P1' or label.startswith('P2_latent')):
            view=identity[2] if label=='P1' else identity[2]+'_'+identity[3][0]+'_'+identity[4]
            matches=comparable[(comparable.dataset==identity[0])&(comparable.task==identity[1])&(comparable['view']==view)]
            if len(matches):
                for col in ('raw_gain','common_adjusted_gain','eog_adjusted_gain'):
                    if col in matches and matches[col].notna().any():
                        metrics[col]=matches[col].median()
                metrics.update(ar_gain=matches.delta_ar.median(),donor_gain=matches.delta_donor.median(),
                    replication_gain=((matches.raw_gain>0)&(matches.delta_ar>0)&(matches.delta_donor>0)).mean()-.5)
        thresholds=dict.fromkeys(('raw_gain','donor_gain','ar_gain','common_adjusted_gain','eog_adjusted_gain',
                                  'replication_gain','attribution_score'),0.)
        gates.append(dict(candidate=label,identity=identity,evidence=metrics,
                          **nvc.evaluate_novel_pattern_gates(metrics,thresholds)))
    if len(preserve):
        for k,g in preserve.query("split=='validation' and condition=='ALL' and band=='alpha' and axis=='opp'").groupby(['dataset','task','view']):
            met={}
            if 'delta_ar' in g and g.delta_ar.notna().any():
                met=dict(donor_gain=g.delta_donor.median(),ar_gain=g.delta_ar.median(),
                         replication_gain=(g.delta_donor>0).mean()-.5)
            gate('P1',k,met)
    if len(tables['discrete']):
        for k,g in tables['discrete'].query("split=='validation'").groupby(['dataset','task','model','path']):
            v=g[g.lag_s==4]
            gate('P2_MI',k,dict(donor_gain=v.excess_mi.median(),replication_gain=(v.excess_mi>0).mean()-.5))
    if len(tables['latent']):
        for k,g in tables['latent'].query("split=='validation'").groupby(['dataset','task','model','path','space','estimator']):
            met=(dict(donor_gain=g.delta_donor.median(),ar_gain=g.delta_ar.median(),
                      replication_gain=(g.delta_donor>0).mean()-.5) if k[-1]=='latent_ridge' else {})
            gate('P2_'+k[-1],k,met)
    ctx=tables['context']
    if len(ctx):
        for k,g in ctx.query("split=='validation'").groupby(['dataset','task','model','family','branch']):
            v=g[g.stratum=='all'].groupby('subject').gain_vs_donor_eeg.mean()
            met=dict(donor_gain=v.median(),replication_gain=(v>0).mean()-.5)
            for strata,metric in [('low_common','common_adjusted_gain'),('low_eog','eog_adjusted_gain')]:
                sub=g[g.stratum==strata]
                if len(sub):
                    met[metric]=sub.groupby('subject').gain_vs_donor_eeg.mean().median()
            gate('P3',k,met)
    if len(attention):
        for k,g in peaks.query("split=='validation'").groupby(['dataset','task','model','family','path']):
            paired=g.dropna(subset=['attention_peak_s','peak_lag_s'])
            metrics={}
            if len(paired)>=3 and paired.attention_empirical_r.notna().any():
                metrics['replication_gain']=paired.attention_empirical_r.iloc[0]
            gate('P3_attention_lag',k,metrics)
    write_json(out/'stage2_novel_pattern_gates.json',dict(candidates=gates,
        interpretation='Only validation. Missing commensurate raw baseline, explicit AR comparison, or independent physiological attribution fails the corresponding gate.'))
    ledger=[]; m5=[]
    for _,rec in shards:
        ds,sub,key=rec['key'].split('|')
        ids={r['id']:r for r in rec['events']}
        admitted=set(rec['admitted'])
        for id_ in rec['planned']:
            v=ids.get(id_,{})
            ledger.append(dict(dataset=ds,subject=sub,record=key,split=rec['split'],id=id_,
                        task=v.get('task') or rec.get('planned_tasks',{}).get(id_),planned=1,admitted=int(id_ in admitted),selected=int(bool(v)),
                        completed=int(v.get('status')=='completed'),stage2_completed=int(v.get('stage2_status')=='completed'),
                        unavailable=int(bool(v) and v['status']=='unavailable'),stage2_unavailable=int(bool(v) and v['stage2_status']=='unavailable'),failed=0,
                        reason=v.get('reason') or v.get('model_reason') or ('V3_QC' if id_ not in admitted else ''),
                        hb_unit=v.get('hb_unit'),valid_steps=v.get('valid_steps')))
        m5.append(dict(dataset=ds,split=rec['split'],subject=sub,record=key,**{k:v for k,v in rec['m5'].items() if k!='segments'},
                       results=json.dumps(rec['m5']['segments'])))
    ledger=pd.DataFrame(ledger)
    if (ledger.id.duplicated().any() or not set(ledger.split)<=set(PUBLIC)
            or (ledger.selected>ledger.admitted).any() or (ledger.completed+ledger.unavailable!=ledger.selected).any()
            or (ledger.stage2_completed+ledger.stage2_unavailable!=ledger.selected).any()):
        raise ValueError('public endpoint denominator integrity failure')
    save('event_denominator.csv',ledger)
    save('continuous_eligibility.csv',pd.DataFrame(m5))
    counts=ledger.groupby(['dataset','split'])[['planned','admitted','selected','completed','stage2_completed','unavailable','failed']].sum().reset_index()
    save('denominators.csv',counts)
    save('subject_task_denominators.csv',ledger.groupby(['dataset','split','task','subject'],dropna=False)[
        ['planned','admitted','selected','completed','stage2_completed','unavailable','stage2_unavailable','failed']].sum().reset_index())
    result=dict(status='completed',records=len(shards),subjects=len({r['key'].rsplit('|',1)[0] for _,r in shards}),
                planned=len(ledger),admitted=int(ledger.admitted.sum()),selected=int(ledger.selected.sum()),
                stage1_completed=int(ledger.completed.sum()),stage2_completed=int(ledger.stage2_completed.sum()),
                m5_segments=sum(v['eligible_segments'] for v in m5),candidate_count=len(gates),
                gates_passed=sum(g['passed'] for g in gates),test_signal_reads=sum(r['split'] not in PUBLIC for _,r in shards))
    def md(t):
        return '\n'.join(['| '+' | '.join(t.columns)+' |','| '+' | '.join(['---']*len(t.columns))+' |']+
                         ['| '+' | '.join(str(round(x,5)) if isinstance(x,float) and np.isfinite(x) else str(x) for x in row)+' |'
                          for row in t.itertuples(index=False,name=None)])
    primary=(end.query("axis=='opp'").groupby(['dataset','task','split','estimator']).agg(subjects=('subject','nunique'),
             delta_AR=('delta_ar','median'),delta_donor=('delta_donor','median'),FDR_pass=('detected','sum')).reset_index() if len(end) else end)
    text=['# Wu EEG–fNIRS 公开分区审计','',f"{result['subjects']} 名被试，{len(shards)} 条记录。窗口分母见下表。",
          '',md(counts),'','## 原始信号','',
          '下表为 α 频带和异色轴的被试中位数。train 使用留一被试，validation 仅用训练被试拟合。FDR_pass 计数要求同时超过 Hb 自回归和供体，且校正 q ≤ 0.05。',
          '',md(primary),'','DSR 使用 2 秒 EEG 原生窗，长时延模型不可用。REFED 保留视频依赖与部分尾窗。Visual 被试间 Hb 幅度已恢复到 v6 相对单位。',
          '',f"M5 找到 {result['m5_segments']} 个达到时长和质量要求的连续片段。逐记录结果见 [持续段](continuous_eligibility.csv)。",
          '','## 冻结模型','',f"验证分区 {len(gates)} 个候选中 {result['gates_passed']} 个通过全部四项证伪门槛。"]
    if len(preserve):
        vals=preserve.query("condition=='ALL' and band=='alpha' and axis=='opp'").drop_duplicates(['dataset','task','split','subject','view'])
        text+=['','下表为 α–异色轴各被试任务行的中位数。', '',md(vals.groupby(['split','view'])[['profile_pearson','peak_lag_drift_s','sign_agreement']].median().reset_index())]
    if len(ctx):
        text+=['','配对输入相对三个对照的 NLL 降幅（nats，正数表示配对更好），仅统计四臂齐全的相同掩蔽目标。','',
               md(ctx.query("stratum=='all'").groupby(['split','model','family'])[['gain_vs_donor_eeg','gain_vs_hb_only','gain_vs_distant_eeg']].median().reset_index())]
    overview=hetero.query("band=='alpha' and axis=='opp'")[['dataset','task','split','subjects','within_median','between_amplitude_r','median_peak_lag_s','maxlag_q']].copy()
    for name,metric,column in [('tcca','canonical_r','held_subject_tCCA'),('network','rho','envelope_HbO_rho')]:
        t=tables[name]
        if len(t):
            if name=='network':
                t=t.query("kind=='envelope' and band=='alpha' and axis=='HbO'")
            overview=overview.merge(t.groupby(['dataset','task','split'])[metric].median().rename(column).reset_index(),how='left')
    text+=['','## 数据集、任务和被试差异','','α–异色轴有符号峰、峰位（秒）、被试间幅度相关，以及匹配网络和留出典型相关的被试中位数。空格表示缺乏支持。',
           '',md(overview),'','[被试为独立单元的双基线联合检验](stage1_subject_inference.csv) · [完整频带和色轴](stage1_heterogeneity_summary.csv) · [两类网络与 Mantel 检验](stage1_network.csv) · [连续段逐记录结果](continuous_eligibility.csv)']
    if len(tables['discrete']):
        mi=tables['discrete'].query("lag_s==4").groupby(['split','model']).agg(
            donor_excess_bits=('excess_mi','median'),maxlag_p_median=('maxlag_p','median')).reset_index()
        text+=['','## 硬 ID 与连续潜向量','','4 秒延迟下，四条 S/O 路径的被试任务行中位数。MI 已扣除供体均值，p 值在每一底层检验内控制延迟搜索。','',md(mi)]
    if len(tables['latent']):
        z=tables['latent'].groupby(['split','model','space','estimator'])[['delta_donor','canonical_r']].median().reset_index()
        text+=['','连续特征采用固定四维投影，vq 表示查表向量，pre 表示量化前编码。岭回归报告相对供体的 ΔR²，tCCA 报告留出相关。','',md(z)]
    if len(attention):
        text+=['','[学习到的注意峰与原始异色轴峰的被试配对及相关](stage2_attention_peaks.csv)。时间网格为 2 秒，位置先验保存在各任务 attention.csv 的 kernel 列。']
    text+=['','[被试结果](stage1_dataset_subject_summary.csv) · [异质性](stage1_heterogeneity_summary.csv) · [保持度](stage2_preservation_summary.csv) · [离散 MI](stage2_mi.csv) · [潜向量](stage2_latent.csv) · [掩蔽上下文](stage2_context_increment.csv) · [证伪门槛](stage2_novel_pattern_gates.json)']
    atomic_text(out/'REPORT.md','\n'.join(text)+'\n')
    write_json(out/'summary.json',result)
    return result


def findings_digest(out):
    """Render a compact digest directly from terminal CSV/JSON evidence."""
    result=json.loads((out/'summary.json').read_text())
    def table(df):
        return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+
            ['| '+' | '.join('—' if pd.isna(v) else (f'{v:.4g}' if isinstance(v,float) else str(v))
                             for v in row)+' |' for row in df.itertuples(index=False,name=None)])
    def read(name):
        try:
            return pd.read_csv(out/name,dtype={'subject':str})
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    raw=read('stage1_dataset_subject_summary.csv')
    h=read('stage1_heterogeneity_summary.csv').query("band=='alpha' and axis=='opp'")
    hetero=h[['dataset','task','split','subjects','within_median','between_amplitude_r','median_peak_lag_s']].copy()
    keys=['dataset','task','split']
    for m in ('fir','hrf_glm'):
        selected=raw.query("estimator==@m and axis=='opp'")
        g=selected.groupby(keys)
        scores=g[['delta_ar','delta_donor']].median().add_prefix(m+'_')
        scores[m+'_pass/n']=g.detected.sum().astype(int).astype(str)+'/'+g.subject.nunique().astype(str)
        hetero=hetero.merge(scores.reset_index(),on=keys,how='left')
    cc=read('stage1_tcca.csv')
    if len(cc):
        hetero=hetero.merge(cc.groupby(keys).canonical_r.median().rename('tCCA').reset_index(),how='left')
    net=read('stage1_network.csv')
    if len(net):
        hetero=hetero.merge(net.query("band=='alpha' and axis=='HbO' and kind=='envelope'").groupby(keys).rho.median().reset_index(),how='left')
    durations=read('continuous_eligibility.csv')
    m5=durations.groupby(['dataset','split']).agg(records=('record','size'),PAC=('eligible_segments','sum'),WPC=('wpc_segments','sum')).reset_index()
    segments=[dict(dataset=r.dataset,split=r.split,seconds=v['seconds'],PAC_MI=v['pac']['mi'],
                   PAC_p=v['pac']['permutation_p'],TE_bits=(v['te'] or {}).get('te_bits'),
                   TE_p=(v['te'] or {}).get('permutation_p'),WPC=v.get('wpc')) for r in durations.itertuples()
              for v in json.loads(r.results)]
    p1=read('stage2_preservation_summary.csv').query("condition=='ALL' and axis=='opp' and band=='alpha'").copy()
    p1['branch']=p1['view'].str.rsplit('_',n=1).str[-1]
    p1=p1.drop_duplicates(['dataset','task','split','subject','view']).groupby(['split','branch'])[
        ['profile_pearson','peak_lag_drift_s','sign_agreement','amplitude_attenuation_ratio']].median().reset_index()
    mi=read('stage2_mi.csv')
    ctx=read('stage2_context_increment.csv')
    latent=read('stage2_latent.csv')
    pieces=[f"完成 {result['records']} 条记录、{result['subjects']} 名被试。{result['planned']} 个计划窗口经 V3 QC 后纳入 {result['admitted']} 个，"
        f"本轮选取 {result['selected']} 个；原始信号完成 {result['stage1_completed']} 个，模型完成 {result['stage2_completed']} 个。",
        '', 'α–异色轴的被试内峰相关、被试间幅度相关、峰时（秒）、两种模型相对 Hb 自回归及供体的 ΔR²、通过 BH 的人数/可评人数、tCCA 和 α 包络–HbO 网络 ρ 如下。表内连续量按被试取中位数，被试间相关按每人一个幅度计算。','',table(hetero),
        '', '连续段资格按原始记录计数，DSR 的事件长时延模型不可用。','',table(m5),
        '', 'P1 表为各模型、被试和任务的描述性中位数，依次列出曲线 Pearson、峰时漂移、符号一致率和峰幅比。','',table(p1)]
    if segments:
        seg=pd.DataFrame(segments)
        pieces+=['','合格连续段的统计量与置换 p 中位数，WPC 为约 0.1 Hz 的诊断值。','',
                 table(seg.groupby(['dataset','split'])[['seconds','PAC_MI','PAC_p','TE_bits','TE_p','WPC']].median().reset_index())]
    if len(mi):
        pieces+=['','P2 在 4 秒延迟的供体校正 MI（bit），以及已搜索延迟的置换 p 中位数。','',
                 table(mi.query("lag_s==4").groupby('split')[['excess_mi','maxlag_p']].median().reset_index())]
    if len(latent):
        pieces+=['','P2 四维线性读出的被试任务中位数。','',
                 table(latent.groupby(['split','space','estimator'])[['delta_donor','canonical_r']].median().reset_index())]
    if len(ctx):
        pieces+=['','P3 三个对照相对真实配对的 NLL 增幅（nats，正数有利于配对）。','',
                 table(ctx.query("stratum=='all'").groupby(['split','family'])[['gain_vs_donor_eeg','gain_vs_hb_only','gain_vs_distant_eeg']].median().reset_index())]
    if len(ctx):
        pieces+=['','相同目标的码向量均方误差，越低越好。','',table(ctx.query("stratum=='all'").groupby(['split','family'])[
                 ['vector_mse_paired','vector_mse_donor_eeg','vector_mse_hb_only','vector_mse_distant_eeg']].median().reset_index())]
    attention=read('stage2_attention_peaks.csv') if (out/'stage2_attention_peaks.csv').is_file() else pd.DataFrame()
    if len(attention):
        ac=attention.drop_duplicates(['dataset','task','split','model','family','path'])
        pieces+=['','跨被试的学习注意峰与实测峰时相关，表中为可定义任务/模型/路径的中位数。','',
                 table(ac.groupby(['split','family']).attention_empirical_r.agg(['median','count']).reset_index())]
    gates=json.loads((out/'stage2_novel_pattern_gates.json').read_text())['candidates']
    fails=Counter(k for g in gates for k,v in g['gates'].items() if not v['passed'])
    pieces+=['',f"P4 验证被试候选 {len(gates)} 项，四门全部通过 {sum(g['passed'] for g in gates)} 项。各门未通过（含缺证）的候选数为 "+'、'.join(f"{k} {v}" for k,v in fails.items())+'。']
    return '\n'.join(pieces)
