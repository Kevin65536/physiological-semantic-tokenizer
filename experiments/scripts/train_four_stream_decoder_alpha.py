"""Compare absolute and dynamic alpha supervision on fixed-ID EEG voltage decoders."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml

import score_four_stream_eeg_hard_attributes as validity
import train_fixed_span_reader as fixed
import train_four_stream_eeg_hard_attributes as physical
import train_four_stream_label_gradient as label
from run_dual_component_tokenizer import _state_refinement_loss, owner_lock
from src.analysis.dual_component_tokenizer import base_training_metrics, eeg_residual_band_energy
from src.foundation.four_stream_label_adaptation import exact_eeg_codes
from src.utils.io import file_sha256, save_npz_atomic, write_json


ROOT = fixed.ROOT
CONFIG = fixed.CONFIG.with_name("four_stream_decoder_alpha_v6.yaml")
ARMS = ("waveform", "alpha")
ALPHA = 2
ANCHOR_OUTPUTS = ("sum", "S", "O")


def contract(path):
    cfg = yaml.safe_load(path.read_text())
    if (cfg["scope"] != dict(fit_splits=["train"], internal_screen_split="train",
                             development="conditional_on_two_seed_screen", test="forbidden", protected="forbidden")
            or tuple(cfg["tasks"]) != physical.TASKS or cfg["parent_seed"] != fixed.CFG["parent_seed"]
            or cfg["shape"] != dict(sites=4, slots=15, samples=400, rate_hz=200)
            or cfg["bands_hz"][ALPHA] != [8, 13] or cfg["seeds"] != [1201, 1217]
            or tuple(cfg["training"]["fit_arms"]) != ARMS or cfg["folds"] != 3):
        raise ValueError("decoder alpha uses only the fixed train-side public panel")
    out = (ROOT / cfg["output"]).resolve()
    if out.parent != label.downstream.SUITE / "20261201_v2":
        raise ValueError("decoder alpha needs a fresh run below the continuation")
    anchor_path = path.with_name(cfg["anchor"])
    anchor, _ = physical.config(anchor_path)
    return cfg, out, anchor


def parameters(net):
    net.eval().requires_grad_(False)
    for branch in net.branches.values():
        layer = branch["output"].synthesis[-1]
        if not isinstance(layer, nn.Conv1d) or layer.kernel_size != (7,) or layer.out_channels != 1:
            raise ValueError("the inherited last voltage convolution changed")
        layer.requires_grad_(True)
    return {name: p for name, p in net.named_parameters() if p.requires_grad}


def readout(net, ids):
    return net.decode_ids({b: ids[:, j].flatten(0, 1) for j, b in enumerate("SO")})


@torch.inference_mode()
def decode_panel(net, ids, batch=16):
    out = {key: [] for key in ANCHOR_OUTPUTS}
    for ix in range(0, len(ids), batch):
        current = readout(net, torch.as_tensor(ids[ix:ix+batch].astype(np.int64)))
        for key in ANCHOR_OUTPUTS:
            out[key].append(current[key].reshape(-1, 4, 15, 400))
    return {k: torch.cat(v) for k, v in out.items()}


def split_people(meta, seed, folds):
    people = np.asarray(sorted(meta.subject.unique()))
    if len(people) < folds:
        raise ValueError("not enough training people for groups")
    return [tuple(x) for x in np.array_split(np.random.default_rng(seed).permutation(people), folds)]


@lru_cache(maxsize=1)
def inputs(config):
    cfg, _, anchor = contract(config)
    data, panel_id = label.panels(cfg, "train")
    parent = fixed.load_parent(cfg["parent_seed"])
    g0, anchor_id = physical.anchors(anchor, "train")
    refs = {}
    for task, part in g0.items():
        label.anchors_by_person(part, data[task]["meta"])
        wave = part["wave"]["x"].reshape(-1, 4, 15, 400)
        ids = []
        with torch.inference_mode():
            for lo in range(0, len(wave), 16):
                ids.append(exact_eeg_codes(parent.nets[0], wave[lo:lo+16])[0].numpy().astype(np.uint16))
        part["ids"] = np.concatenate(ids)
        d = data[task]
        refs[task] = decode_panel(parent.nets[0], d["ids"])
        d["targets"] = band_log(d["eeg"], d["scale"], cfg["bands_hz"])
        part["targets"] = band_log(wave, part["scale"].reshape(-1, 4), cfg["bands_hz"])[..., ALPHA]
    integer_cache = {
        task: {"anchor_train_ids": hashlib.sha256(part["ids"].tobytes()).hexdigest(),
               "event_train_ids": hashlib.sha256(data[task]["ids"].tobytes()).hexdigest()}
        for task, part in g0.items()
    }
    return parent, g0, data, refs, dict(panel=panel_id, anchors=anchor_id, frozen_ids=integer_cache)


def band_log(wave, scale, bands):
    energy = eeg_residual_band_energy(wave, bands) * scale[..., None, None].square()
    return 10 * energy.clamp_min(1e-20).log10()


def fit_allocation(g0, held):
    for task, part in g0.items():
        meta = part["events"]
        outside = ~meta.subject.isin(held[task])
        groups = {person: [record.index.to_numpy() for _, record in person_rows.groupby("record")]
                  for person, person_rows in meta[outside].groupby("subject")}
        train = [groups[key] for key in sorted(groups)]
        sigma = part["targets"][outside.to_numpy()].std((0, 2), unbiased=False)
        if not torch.isfinite(sigma).all() or (sigma <= 1e-6).any() or not train:
            raise ValueError("invalid fixed training alpha scale")
        yield task, (train, sigma)


def anchor_batch(part, indices):
    sites = (4 * indices[:, None] + np.arange(4)).ravel()
    arrays = {k: v[sites] for k, v in part["wave"].items()}
    arrays.update(o=arrays["x"] - arrays["s"], mask=torch.ones_like(arrays["x"], dtype=torch.bool))
    return arrays, torch.as_tensor(part["ids"][indices].astype(np.int64)), part["scale"][sites]


def update_loss(net, ids, batch, scale, sigma, bands, weights):
    result = readout(net, ids)
    result["commitment"] = batch["x"].new_zeros(())
    loss, terms = _state_refinement_loss(result, batch, dict(sum_weight=.5, derivative_weight=.1))
    target = band_log(batch["x"].reshape(-1, 4, 15, 400), scale.view(-1, 4), bands)[..., ALPHA]
    estimate = band_log(result["sum"].reshape(-1, 4, 15, 400), scale.view(-1, 4), bands)[..., ALPHA]
    error = (estimate - target) / sigma[None, :, None]
    absolute = error.square().mean()
    centered = (error - error.mean(-1, keepdim=True)).square().mean()
    spectral = weights["absolute_alpha"] * absolute + weights["within_window_alpha"] * centered
    return loss+spectral, {k: float(v.detach()) for k,v in dict(terms, absolute_alpha=absolute, centered_alpha=centered).items()}


def run_arm(base, g0, allocation, cfg, arm, seed, fold, path, identity):
    net = copy.deepcopy(base.nets[0])
    trainable = parameters(net)
    tr = cfg["training"]
    loss_weight = tr["fit_arms"][arm]
    opt = torch.optim.AdamW(list(trainable.values()), lr=tr["lr"], weight_decay=0.0)
    path.mkdir(exist_ok=True, parents=True)
    checkpoint = path / "checkpoint.pt"
    progress = []
    identity = dict(identity, arm=arm, seed=seed, fold=fold)
    step = 0
    if checkpoint.is_file():
        old = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if old["identity"] != identity or set(old["parameters"]) != set(trainable):
            raise ValueError("decoder checkpoint identity or tuned parameters changed")
        with torch.no_grad():
            for key, value in old["parameters"].items():
                trainable[key].copy_(value)
        opt.load_state_dict(old["optimizer"])
        step, progress = old["step"], old["progress"]
    start = time.monotonic()
    for i in range(step, tr["steps"]):
        task = cfg["tasks"][i % len(cfg["tasks"])]
        groups, sigma = allocation[task]
        rng = np.random.default_rng(np.random.SeedSequence([seed, fold, i]))
        positions = physical.draw(rng, groups, tr["crops_per_step"])[::4] // 4
        batch, ids, scale = anchor_batch(g0[task], positions)
        opt.zero_grad(set_to_none=True)
        loss, terms = update_loss(net, ids, batch, scale, sigma, cfg["bands_hz"], loss_weight)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(list(trainable.values()), tr["clip"], error_if_nonfinite=True)
        opt.step()
        progress.append(dict(task=task, positions=positions.tolist(), total=loss.item(), gradient=norm.item(), **terms))
        if (i+1) % tr["checkpoint_interval"] == 0 or i+1 == tr["steps"]:
            fixed.checkpoint(checkpoint, dict(identity=identity, step=i+1,
                parameters={k: p.detach() for k,p in trainable.items()}, optimizer=opt.state_dict(), progress=progress))
            print(f"seed={seed} fold={fold} {arm} step={i+1} elapsed_s={time.monotonic()-start:.1f}", flush=True)
    state = base.nets[0].state_dict()
    updated = net.state_dict()
    for key in state.keys() - trainable.keys():
        if not torch.equal(state[key], updated[key]):
            raise ValueError(f"a frozen tensor changed: {key}")
    if all(torch.equal(state[k], updated[k]) for k in trainable):
        raise ValueError("decoder failed to update any output tensor")
    write_json(path/"done.json",dict(status="completed", step=tr["steps"], identity=identity,
                                     checkpoint=file_sha256(checkpoint), tunable_parameters=sum(p.numel() for p in trainable.values())))
    return net, [(r["task"],r["positions"]) for r in progress]


def fixed_gains(prediction, truth, meta):
    bias = (truth - prediction).mean(2)
    weights = 1 / meta.groupby("subject").subject.transform("size").to_numpy()
    return 10**(np.average(bias, axis=0, weights=weights)/20)


def apply_gains(wave, gain, bands):
    shape = wave.shape
    flat = wave.flatten(-2)
    hz = torch.fft.rfftfreq(flat.shape[-1], 1/200)
    freq = torch.ones(4,len(hz),dtype=wave.dtype)
    for j,(lo,hi) in enumerate(bands):
        freq[:,(hz >= lo) & (hz < hi)] = torch.as_tensor(gain[:,j],dtype=freq.dtype)[:,None]
    return torch.fft.irfft(torch.fft.rfft(flat) * freq,n=flat.shape[-1]).reshape(shape)


def affine_gain(fit_pred, fit_y, test_pred, meta):
    weights = 1 / meta.groupby("subject").subject.transform("size").to_numpy()
    p,y = np.asarray(fit_pred.mean(2)), np.asarray(fit_y.mean(2))
    pm, ym = (np.average(x, axis=0, weights=weights) for x in (p,y))
    slope = (np.average((p-pm)*(y-ym),axis=0,weights=weights)
             / np.maximum(1e-8,np.average((p-pm)**2,axis=0,weights=weights))).clip(0)
    return (np.asarray(test_pred)-pm[None,:,None])*slope[None,:,None]+ym[None,:,None], slope


def corr(x, y, floor):
    xx, yy = np.sum(x*x), np.sum(y*y)
    return float(np.sum(x*y)/np.sqrt(xx*yy)) if min(xx,yy) > floor else np.nan


def score_records(pred, truth, meta, variance, spec):
    scale = np.sqrt(variance)
    rows = []
    for (p,record), group in meta.groupby(["subject","record"]):
        ix = group.index.to_numpy()
        y,x = [value[ix].mean(2) for value in (truth,pred)]
        yy,xx = [(v-v.mean(0))/scale for v in (y,x)]
        r = corr(xx,yy,spec["degenerate_record_variance"])
        status = "scored"
        if len(ix) < spec["min_events_per_record"]:
            status="too_few_events"
        elif not np.isfinite(r):
            status="degenerate_centered_variance"
        vw,pw = [(z[ix]-z[ix].mean(2,keepdims=True))/scale[None,:,None] for z in (truth,pred)]
        rows.append(dict(subject=p,record=record,events=len(ix),status=status,
                         corr=r if status=="scored" else None,
                         centered_nmse=float(np.mean((xx-yy)**2)) if status=="scored" else None,
                         centered_window_corr=corr(vw,pw,spec["degenerate_record_variance"]),
                         centered_window_nmse=float(np.mean((vw-pw)**2)), bias_db=float((x-y).mean())))
    return pd.DataFrame(rows)


def alpha_cross_phase(result, target, scales):
    window=torch.hann_window(400,periodic=False)
    def transformed(x):
        return torch.fft.rfft((x-x.mean(-1,keepdim=True))*window)[...,16:26]
    x,s,o,y = [transformed(w) for w in (result["sum"],result["S"],result["O"],target)]
    phase = (x*y.conj()).sum(-1).real / ((x.abs().square().sum(-1)*y.abs().square().sum(-1)).clamp_min(1e-30).sqrt())
    norm=(2/(400*window.square().sum())) * scales[...,None].square()
    cross=2*(s*o.conj()).sum(-1).real*norm
    reconstructed=x.abs().square().sum(-1)*norm
    parts=(s.abs().square()+o.abs().square()).sum(-1)*norm+cross
    torch.testing.assert_close(reconstructed,parts,atol=1e-5,rtol=1e-5)
    return phase.numpy(),cross.numpy()


def score_fold_task(cfg, task, held, data, refs, g0, models, base, out, seed, fold):
    choice = data["meta"].subject.isin(held).to_numpy()
    fit, eva = ~choice,choice
    held_meta=data["meta"][eva].reset_index(drop=True)
    measured=data["targets"].numpy()
    raw_hat={k:v[eva] for k,v in refs.items()}
    phi, X = band_log(refs["sum"],data["scale"],cfg["bands_hz"]), data["targets"]
    gain=fixed_gains(phi[fit].numpy(),X[fit].numpy(),data["meta"][fit])
    g_so={k:apply_gains(raw_hat[k],gain,cfg["bands_hz"]) for k in "SO"}
    g_so["sum"]=g_so["S"]+g_so["O"]
    affine,slope=affine_gain(phi[fit,...,ALPHA],X[fit,...,ALPHA],phi[eva,...,ALPHA],data["meta"][fit])
    variance=measured[fit,...,ALPHA].mean(2).var(0)
    if (variance <= 1e-8).any():
        raise ValueError("held event metric lacks fixed training scale")
    forecasts={"parent":raw_hat,"constant_voltage_gain":g_so}
    for name, net in models.items():
        forecasts[name]=decode_panel(net,data["ids"][eva])
    counts=[]
    details=[]
    arrays={"events":held_meta.id.to_numpy(dtype=str),"measured_db":measured[eva],"gain":gain,"affine_slope":slope,
            "train_window_alpha_variance":variance,"ids":data["ids"][eva],"train_people":np.array(sorted(set(data["meta"].subject[fit])))}
    for name,pred in forecasts.items():
        est=band_log(pred["sum"],data["scale"][eva],cfg["bands_hz"]).numpy()
        counts.append(score_records(est[...,ALPHA],measured[eva,...,ALPHA],held_meta,variance,cfg["screen"]).assign(arm=name))
        ph,cross=alpha_cross_phase(pred,data["eeg"][eva],data["scale"][eva])
        arrays[name+"_db"]=est
        arrays[name+"_alpha_cross_term_uv2"]=cross
        arrays[name+"_alpha_phase_similarity"]=ph
        for person,sub in held_meta.groupby("subject"):
            ix=sub.index.to_numpy()
            details.append(dict(subject=person,arm=name,alpha_phase_similarity=float(np.mean(ph[ix])),
                                alpha_cross_term_uv2=float(np.mean(cross[ix])),
                                **{f"bias_{lo}_{hi}_db":float((est[ix,...,j]-measured[eva][ix,...,j]).mean())
                                   for j,(lo,hi) in enumerate(cfg["bands_hz"])}))
    counts.append(score_records(affine,measured[eva,...,ALPHA],held_meta,variance,cfg["screen"]).assign(arm="train_affine_alpha"))
    arrays["train_affine_alpha_db"]=affine
    save_npz_atomic(out/f"{task}_alpha_predictions.npz",**arrays)
    table=pd.concat(counts,ignore_index=True).assign(task=task,seed=seed,fold=fold)
    table.to_csv(out/f"{task}_records.csv",index=False)
    pd.DataFrame(details).assign(task=task,seed=seed,fold=fold).to_csv(out/f"{task}_bands_phase.csv",index=False)

    g0_held=np.flatnonzero(g0["events"].subject.isin(held))
    site_ix=(4*g0_held[:,None]+np.arange(4)).ravel()
    truth={k:v[site_ix].numpy() for k,v in g0["wave"].items()}
    truth.update(o=truth["x"]-truth["s"],mask=np.ones_like(truth["x"],dtype=bool))
    results=[]
    for name,net in {"parent":base.nets[0],**models}.items():
        measurements=decode_panel(net,g0["ids"][g0_held])
        fields={key: val.flatten(0,1).numpy() for key,val in measurements.items()}
        scores=base_training_metrics(fields,truth,1)
        persons=np.repeat(g0["events"].subject.iloc[g0_held].to_numpy(),4)
        for j,key in enumerate("XSO"):
            results.append(pd.DataFrame(dict(subject=persons,arm=name,component=key,
               nmse=scores["nmse"][:,j,0],corr=scores["correlation"][:,j,0])))
    pd.concat(results,ignore_index=True).assign(task=task,seed=seed,fold=fold).to_csv(out/f"{task}_voltage.csv.gz",index=False)


def fit_fold(path, seed, fold):
    cfg, folder, _ = contract(path)
    out=folder/f"seed_{seed}"/f"fold_{fold}"
    with owner_lock(out):
        parent,g0,data,refs,incoming=inputs(path)
        identity=dict(incoming,contract=file_sha256(path),source=file_sha256(Path(__file__)))
        terminal=out/"summary.json"
        if terminal.is_file():
            receipt=fixed.base.read(terminal)
            if receipt["status"] != "completed" or receipt["identity"] != identity:
                raise ValueError("fold score identity changed")
            return out
        held={task:split_people(part["meta"],seed,cfg["folds"])[fold] for task,part in data.items()}
        allocation=dict(fit_allocation(g0,held))
        models, draws = {},{}
        for name in ARMS:
            models[name],draws[name]=run_arm(parent,g0,allocation,cfg,name,seed,fold,out/name,identity)
        if draws["waveform"] != draws["alpha"]:
            raise ValueError("waveform and alpha used different G0 anchors")
        exposures=[]
        for i,(task,crops) in enumerate(draws["alpha"],1):
            exposures.append(g0[task]["events"].iloc[crops].assign(step=i))
        pd.concat(exposures,ignore_index=True).to_csv(out/"same_draws.csv.gz",index=False)
        for task in cfg["tasks"]:
            score_fold_task(cfg,task,held[task],data[task],refs[task],g0[task],models,parent,out,seed,fold)
        write_json(terminal,dict(status="completed",identity=identity,held_people=held,steps=cfg["training"]["steps"],
                                 exact_codes=True,updated=[k for k,p in models["alpha"].named_parameters() if p.requires_grad]))
    return out


def summarise(cfg, anchor, out, folders):
    records=pd.concat([pd.read_csv(f/f"{task}_records.csv") for f in folders for task in cfg["tasks"]],ignore_index=True)
    voltage=pd.concat([pd.read_csv(f/f"{task}_voltage.csv.gz") for f in folders for task in cfg["tasks"]],ignore_index=True)
    vol=voltage.groupby(["task","seed","arm","subject","component"])[["nmse","corr"]].mean().groupby(level=[0,1,2,4]).mean()
    groups=["task","seed","arm","subject"]
    people=records.groupby(groups).agg(corr=("corr","mean"),nmse=("centered_nmse","mean"),
        all_records_ok=("status",lambda x: x.eq("scored").all()),bias_db=("bias_db","mean"),
        within_window_corr=("centered_window_corr","mean"),within_window_nmse=("centered_window_nmse","mean")).reset_index()
    spec=cfg["screen"]
    pairs=[]
    per_person=[]
    for (task,seed), group in people.groupby(["task","seed"]):
        pivot=group.set_index(["arm","subject"])
        candidate=pivot.loc["alpha"]
        for ref in spec["reference"]:
            control=pivot.loc[ref]
            assert candidate.index.equals(control.index)
            gain_r=candidate["corr"]-control["corr"]
            gain_m=control.nmse-candidate.nmse
            usable=bool(candidate.all_records_ok.all() and control.all_records_ok.all())
            if task==spec["primary"]:
                pass_gate=usable and gain_r.mean() >= spec["corr_increase"] and gain_m.mean() >= spec["centered_nmse_reduction"]
                pass_gate=pass_gate and min(gain_r.gt(0).mean(),gain_m.gt(0).mean()) >= spec["positive_people_fraction"]
            else:
                pass_gate=usable and gain_r.mean() >= -spec["companion_corr_loss_max"] and gain_m.mean() >= -spec["companion_centered_nmse_increase_max"]
            pairs.append(dict(task=task,seed=int(seed),reference=ref,valid=usable,people=len(gain_m),
                corr_gain=float(gain_r.mean()),nmse_reduction=float(gain_m.mean()),corr_positive=int(gain_r.gt(0).sum()),
                nmse_positive=int(gain_m.gt(0).sum()),passed=bool(pass_gate)))
            per_person.append(pd.DataFrame(dict(subject=candidate.index,corr_gain=gain_r,nmse_reduction=gain_m)).assign(task=task,seed=seed,reference=ref))
    guards=[]
    limits=anchor["guardrails"]
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            pp,aa=[vol.loc[(task,seed,k)] for k in ("parent","alpha")]
            change=aa.nmse/pp.nmse-1
            macro=aa.nmse.mean()/pp.nmse.mean()-1
            c=aa["corr"]-pp["corr"]
            guards.append(dict(task=task,seed=seed,macro_nmse_relative=float(macro),relative_nmse=change.to_dict(),
                corr_change=c.to_dict(),passed=bool(macro <= limits["macro_nmse_relative_increase_max"]
                   and change.max() <= limits["component_nmse_relative_increase_max"]
                   and c.min() >= -limits["component_correlation_drop_max"])))
    admitted=bool(all(p["passed"] for p in pairs) and all(g["passed"] for g in guards))
    records.to_csv(out/"records.csv",index=False)
    people.to_csv(out/"people.csv",index=False)
    pd.concat(per_person,ignore_index=True).to_csv(out/"paired_people.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"paired_scores.csv",index=False)
    write_json(out/"summary.json",dict(status="completed",train_only=True,admitted_to_development=admitted,
           guards=guards,pairs=pairs,fits=2*len(folders),folds=[str(f.relative_to(out)) for f in folders]))


def benchmark(n):
    from run_single_vq_capacity import model_task, resolved
    from src.tokenizers.dual_component_tokenizer import build_base_tokenizer
    torch.manual_seed(1201)
    net=build_base_tokenizer(resolved("eeg",128,17),model_task("eeg",8192),single_id_spectrum=True)
    for b in "SO": net.branches[b]["quantizer"].initialized.fill_(True)
    tune=parameters(net)
    x=torch.randn(32,15,400); s=.4*x
    batch=dict(x=x,s=s,o=x-s,mask=torch.ones_like(x,dtype=torch.bool))
    for k in "xso": batch["v"+k]=torch.ones(32,1,1); batch["dv"+k]=torch.ones(32,1)
    ids=torch.randint(8192,(8,2,4,15)); sigma=torch.rand(4)+1; scale=torch.ones(32)
    settings=dict(absolute_alpha=.01,within_window_alpha=.01)
    saved={k:v.clone() for k,v in net.state_dict().items()}
    optimizer=torch.optim.AdamW(list(tune.values()),lr=3e-5)
    samples=[]
    for i in range(n+1):
        start=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss,_=update_loss(net,ids,batch,scale,sigma,[[1,4],[4,8],[8,13],[13,30],[30,45]],settings)
        loss.backward(); optimizer.step()
        if i: samples.append(time.monotonic()-start)
    assert all(torch.equal(net.state_dict()[key],saved[key]) for key in saved.keys()-tune.keys())
    assert any(not torch.equal(net.state_dict()[key],saved[key]) for key in tune)
    result=readout(net,ids)
    torch.testing.assert_close(result["sum"],result["S"]+result["O"],atol=0,rtol=0)
    print(json.dumps(dict(status="passed",trainable_parameters=sum(p.numel() for p in tune.values()),
                          threads=torch.get_num_threads(),median_s=float(np.median(samples)),steps_s=1/np.median(samples))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("check","synthetic","screen"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    cfg,out,anchor=contract(args.config)
    if args.stage=="check":
        print(cfg["experiment_id"])
    elif args.stage=="synthetic":
        label.worker_threads(args.threads)
        benchmark(6)
    else:
        with owner_lock(out):
            resolved=out/"resolved.yaml"
            if resolved.is_file() and resolved.read_bytes()!=args.config.read_bytes():
                raise ValueError("cannot change versioned pre-result plan")
            resolved.write_bytes(args.config.read_bytes())
            jobs=[(seed,fold) for seed in cfg["seeds"] for fold in range(cfg["folds"])]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn"),
                  initializer=label.worker_threads,initargs=(args.threads,)) as pool:
                running={pool.submit(fit_fold,args.config,*job):job for job in jobs}
                done,failed={},[]
                for future in as_completed(running):
                    job=running[future]
                    try:
                        done[job]=future.result()
                    except Exception as error:
                        print(f"decoder screen failed {job}: {error!r}",flush=True)
                        failed.append(dict(seed=job[0],fold=job[1],error=repr(error)))
            if failed:
                write_json(out/"failed.json",dict(status="incomplete",failed=failed))
                raise RuntimeError(f"{len(failed)} decoder folds failed")
            summarise(cfg,anchor,out,[done[job] for job in jobs])


if __name__=="__main__":
    main()
