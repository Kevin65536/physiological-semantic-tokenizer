"""Assess within-visit optical shape-word occupancy in two public CMx MA sessions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from threadpoolctl import threadpool_limits
import yaml

import score_open_cmx_codec as earlier
from run_dual_component_tokenizer import owner_lock
from src.analysis.hb_shape_sequence import align_words
from src.data import cmx7_mm_context as context
from src.utils.io import file_sha256


ROOT = earlier.source.ROOT
OUT = earlier.OUTPUT.parent.with_name("cmx_repeat")
CONFIG = earlier.CONFIG.with_name("open_cmx_repeat_v1.yaml")
PEOPLE = ("sub-007", "sub-009", "sub-015", "sub-016", "sub-021", "sub-022", "sub-024", "sub-025")
SESSIONS = ("ses-01", "ses-03")
SAMPLES = earlier.N_SAMPLES
CLIPS = earlier.N_CLIPS
SITES = earlier.SITES
SEEDS = earlier.upstream.SEEDS
BOUNDS = (0, 10, 20, 29)
K = 16


def config(path=CONFIG):
    cfg = yaml.safe_load(path.read_text())
    wanted = dict(public_validation=list(PEOPLE), sessions=list(SESSIONS), task=earlier.TASK,
                  modality="nirs", protected="forbidden", test="forbidden",
                  analysis_intent="exploratory_within_visit_repeat_followup")
    if (cfg["experiment_id"] != "TK-OPEN-CMX-REPEAT-v1" or ROOT / cfg["output"] != OUT
            or cfg["source_release"] != "OpenNeuro ds007554 v1.0.0 / NEMAR on007554 v1.0.0"
            or cfg["source_contracts"] != [earlier.source.CONFIG.name, context.CONTRACT.name, earlier.CONFIG.name]
            or cfg["scope"] != wanted
            or cfg["coordinates"] != dict(sites=list(SITES),
                                         inherited_support="open_cmx_codec_v1_nonoverlapping_six_second_10_Hz",
                                         phase_clip_bounds=list(BOUNDS), allowed_native_rates_hz=[10, 50],
                                         minimum_common_clips_per_site_phase=6, minimum_people_per_rate=2,
                                         support="intersect_exact_clip_indices_across_both_sessions_and_all_participants_within_rate")
            or cfg["representations"]["seeds"] != list(SEEDS)):
        raise ValueError("unregistered public MA optical repeat scope")
    native = yaml.safe_load((ROOT / context.CONTRACT).read_text())
    if native["scope"]["cohorts"]["validation"] != dict(sessions=["ses-03"], people=[int(s[-3:]) for s in PEOPLE]):
        raise ValueError("repeat people must be the registered v2 public validation roster")
    old = earlier.config()
    if not set(PEOPLE).issubset(earlier.ASSESSMENT) or set(PEOPLE) & set(old["scope"]["public_calibration"]):
        raise ValueError("repeat people cannot include calibration")
    earlier.coordinate()
    return cfg, old


def rate_group(rate):
    candidates = (10, 50)
    rate = float(rate)
    best = min(candidates, key=lambda r: abs(rate-r))
    if not np.isfinite(rate) or abs(rate-best) / best > .01:
        raise ValueError("unsupported native optical sample rate")
    return best


def trusted_v1():
    folder = earlier.OUTPUT
    summary_file = folder / "summary.json"
    summary = json.loads(summary_file.read_text())
    names = ["calibration.json", "assessment_support.csv", "assessment_records.json"]
    if (summary["status"] != "completed" or summary["experiment"] != "TK-OPEN-CMX-CODEC-v1"
            or summary["identity"]["protocol_sha256"] != file_sha256(earlier.CONFIG)
            or summary["identity"]["coordinate_clarification_sha256"] != file_sha256(earlier.COORDINATE)
            or summary["calibration_sha256"] != summary["files"]["calibration.json"]
            or any(file_sha256(folder / name) != summary["files"][name] for name in names)):
        raise ValueError("frozen source MA calibration and assessment identity changed")
    calibration = json.loads((folder / names[0]).read_text())
    support = calibration["support"]
    if support["planned_people"] != 6 or support["scored_people"] != 6 or set(support["per_person"]) != set(earlier.CALIBRATION):
        raise ValueError("repeat expects the original six calibration participants")
    return summary, calibration["transform"], file_sha256(summary_file)


def check_optical(hb, events):
    measurement = hb.measurement
    pairs = tuple(hb.pair_names)
    start = float(events.loc[events.trial_type.eq("start"), "onset"].item())
    if (hb.unit != earlier.UNIT or set(loc for loc, region in zip(pairs, hb.regions, strict=True) if region == "PFC") != set(SITES)
            or measurement["wavelengths_nm"] != [760, 850] or measurement["source_detector_distance_cm"] != 3.0
            or measurement["partial_pathlength_factor"] != 6.0 or measurement["producer_distance_mm"]["PFC"] != 35
            or measurement["baseline"]["kind"] != "per_record_optical_median"
            or measurement["baseline"]["seconds"] != [start-5,start]):
        raise ValueError("retained CMx optical coordinate and site identities differ")
    return rate_group(measurement["sample_rate_hz"])


def load_first(workers):
    from src.data import unified_physiology

    folder = earlier.OUTPUT
    retained = pd.read_csv(folder / "assessment_support.csv")
    ref = retained.loc[retained.subject.isin(PEOPLE)].reset_index(drop=True)
    # Reuse the exact verified optical entry without opening the rest of the earlier cohort's arrays.
    reconstructed, waves, metadata = earlier.load_group(earlier.make_reader(unified_physiology), PEOPLE, workers)
    pd.testing.assert_frame_equal(reconstructed, ref, check_exact=False, atol=1e-8, rtol=1e-8)
    archived = json.loads((folder / "assessment_records.json").read_text())
    rates = {}
    for subject in PEOPLE:
        now = metadata[subject]
        if now.get("relative_recipe_identity"):
            rate = now["measurement"]["sample_rate_hz"]
            if rate_group(rate) != rate_group(archived[subject]["measurement"]["sample_rate_hz"]):
                raise ValueError("session 01 optical clock changed since retained assessment")
            rates[subject] = rate_group(rate)
    return reconstructed, waves, rates

def load_third(subject):
    try:
        hb, events, provenance = context.load_cmx_context_optical_record(ROOT, subject, "ses-03", earlier.TASK, split="validation")
        rate = check_optical(hb, events)
        times, values, valid = earlier.matched_grid(*earlier.normalize_sites(
            hb.timestamps_s, hb.values, hb.valid_mask, tuple(hb.pair_names), hb.unit))
        ledger, clips = earlier.windows(subject, times, values, valid, earlier.active_starts(events))
        return ledger.assign(session=SESSIONS[1]), clips, rate, provenance["source_manifest_sha256"], None
    except (OSError, ValueError) as e:
        ledger, clips, _ = earlier.unavailable(subject, str(e))
        return ledger.assign(session=SESSIONS[1]), clips, None, None, str(e)


def assemble(ledger, waves):
    needed = pd.MultiIndex.from_product([PEOPLE, SESSIONS, SITES, range(CLIPS)], names=["subject","session","site","clip"])
    actual = pd.MultiIndex.from_frame(ledger[needed.names])
    if actual.has_duplicates or set(actual) != set(needed) or not ledger.session.isin(SESSIONS).all():
        raise ValueError("repeat opportunity ledger does not match the fixed denominator")
    flags = ledger.status.eq("scored").to_numpy()
    if len(waves) != flags.sum() or waves.shape[1:] != (SAMPLES, 2) or not np.isfinite(waves).all():
        raise ValueError("optical clip waveforms differ from the valid opportunity ledger")
    aligned = np.full((len(needed), SAMPLES, 2), np.nan, dtype=np.float32)
    aligned[needed.get_indexer(actual[flags])] = waves
    return (aligned.reshape(len(PEOPLE),len(SESSIONS),len(SITES),CLIPS,SAMPLES,2),
            np.isfinite(aligned[:,0,0]).reshape(len(PEOPLE),len(SESSIONS),len(SITES),CLIPS))


def analog_words(normalized):
    """Four fixed binary measurements without any fit to the repeat participants."""
    t = np.arange(SAMPLES, dtype=float)
    t = (t - t.mean()) / t.std()
    positive = np.einsum("...tc,t->...c", normalized, t) > 0
    rough = (np.sqrt(np.mean(np.diff(normalized, axis=-2)**2, axis=-2)) >
             np.sqrt(np.mean(np.diff(t)**2)))
    return positive[...,0] + 2*positive[...,1] + 4*rough[...,0] + 8*rough[...,1]


def encode(waves, valid, frozen, transform):
    calibrated = waves[valid] * np.asarray(transform["multiplier"], dtype=np.float32) + np.asarray(transform["offset"], dtype=np.float32)
    contours = {}
    anchor = frozen[SEEDS[0]].shapes
    actual = []
    for seed in SEEDS:
        codec = frozen[seed]
        word = np.full(valid.shape, -1, np.int8)
        mapping = align_words(codec.shapes, anchor)
        ids = codec.encode(calibrated, False)[:,3]
        word[valid] = mapping[ids]
        actual.append(word)
        contours[seed] = codec.shapes[np.argsort(mapping)]
        np.testing.assert_array_equal(codec.floor, frozen[SEEDS[0]].floor)
    first = frozen[SEEDS[0]]
    _, _, normalized = earlier.factorized.model.factors(calibrated / first.scale, first.floor)
    simple = np.full(valid.shape,-1,np.int8)
    simple[valid] = analog_words(normalized)
    shapes = np.full((*valid.shape,SAMPLES,2),np.nan)
    shapes[valid] = normalized
    return dict(words=np.stack(actual,axis=-1), simple=simple[...,None]), shapes, contours


def js_divergence(p, q):
    """Jensen–Shannon divergence in bits without a square root."""
    m = (p+q)/2
    return (rel_entr(p,m)+rel_entr(q,m)).sum(-1)/(2*np.log(2))


def common_cells(support, i, rate, minimum):
    blocks = support[i].all(axis=(0,1))
    for site, phase in product(range(len(SITES)), range(len(BOUNDS)-1)):
        lo, hi = BOUNDS[phase:phase+2]
        common = np.flatnonzero(blocks[site,lo:hi])+lo
        available = support[i,:,site,lo:hi].sum(axis=(0,2))
        yield site,phase,common,dict(native_rate=rate, site=SITES[site], phase=phase+1, proposed_per_record=hi-lo,
                                    session01_valid=int(available[0]), session03_valid=int(available[1]),
                                    common_clips=len(common), eligible=len(common)>=minimum)


def distance_tensor(ids, i, sites, minimum):
    matrices = np.full((len(SITES),3,len(i),len(i),ids.shape[-1]),np.nan)
    for site,phase,clips,_ in sites:
        if len(clips)<minimum:
            continue
        codes = ids[i,:,site][:,:,clips,:]
        if (codes<0).any() or (codes>=K).any():
            raise ValueError("unavailable word entered the common support")
        proportions = (np.eye(K)[codes].sum(axis=2)+.5)/(len(clips)+.5*K)
        matrices[site,phase] = js_divergence(proportions[:,0,None],proportions[None,:,1])
    return matrices


def average_cells(matrix, pool_seeds=True):
    """Each available phase is equal within site. Each available site is equal."""
    use = np.isfinite(matrix).all(axis=(2,3,4))
    site_means = [matrix[i, use[i]].mean(0) for i in range(len(matrix)) if use[i].any()]
    if not site_means:
        return None
    result = np.mean(site_means, axis=0)
    return result.mean(-1) if pool_seeds else result


def assigned_improvement(matrix, p):
    n = len(matrix)
    # Each direction gets equal weight: each participant can be either session's anchor.
    own = matrix[np.arange(n),p]
    donor = (matrix.sum(axis=1)+matrix.sum(axis=0)[p]-2*own)/(2*(n-1))
    return donor, donor-own


def evaluate(assignments):
    """Use every rate-stratified reassignment with participant-equal pooling."""
    names = ("words","simple","words_minus_simple")
    for matrices in assignments:
        if len(matrices["words"]) < 2:
            raise ValueError("every permutation block needs at least two public participants")
    lengths = [len(x["words"]) for x in assignments]
    samples = np.zeros((1,3))
    for matrices,n in zip(assignments,lengths,strict=True):
        local = []
        for p in permutations(range(n)):
            ix = np.array(p)
            t = [assigned_improvement(matrices[name],ix)[1].sum() for name in names[:2]]
            local.append([*t,t[0]-t[1]])
        samples = (samples[:,None,:]+np.array(local)[None,:,:]).reshape(-1,3)
    samples /= sum(lengths)
    # itertools.permutations yields identity first for each fixed ordered roster.
    observed = samples[0]
    return dict(matchings=len(samples), metrics={name: dict(observed_bits=float(observed[j]),
        exact_upper_p=float(np.mean(samples[:,j]>=observed[j]-1e-12)),
        null_quantiles=np.quantile(samples[:,j],[.025,.5,.975]).tolist())
        for j,name in enumerate(names)}), samples


def blocks(cfg, rates, valid, codes):
    assignments, cells, subjects, roster, seeds, maps = [], [], [], [], [], {}
    minimum = cfg["coordinates"]["minimum_common_clips_per_site_phase"]
    for rate in (10,50):
        i = np.flatnonzero((rates[:,0]==rate)&(rates[:,1]==rate))
        summary = dict(native_rate=rate, people=len(i), members=[PEOPLE[x] for x in i],
                       available_cells=0, matched_clips_per_record=0, offered_clips_per_record=len(SITES)*CLIPS)
        if len(i)<cfg["coordinates"]["minimum_people_per_rate"]:
            roster.append(dict(summary,status="insufficient_same_rate_donors"))
            continue
        meta = list(common_cells(valid,i,rate,minimum))
        cells.extend(row for _,_,_,row in meta)
        summary.update(available_cells=sum(len(c)>=minimum for _,_,c,_ in meta),
                       matched_clips_per_record=sum(len(c) for _,_,c,_ in meta if len(c)>=minimum))
        detail = {arm: average_cells(distance_tensor(ids,i,meta,minimum), pool_seeds=False) for arm,ids in codes.items()}
        models = {arm: score.mean(-1) if score is not None else None for arm,score in detail.items()}
        if models["words"] is None:
            roster.append(dict(summary,status="no_common_clip_cells"))
            continue
        assignments.append(models)
        roster.append(dict(summary,status="scored"))
        maps[rate]=(i,models)
        for j,seed in enumerate(SEEDS):
            got, delta = assigned_improvement(detail["words"][...,j], np.arange(len(i)))
            for n,x in enumerate(i):
                seeds.append(dict(subject=PEOPLE[x], native_rate=rate, seed=seed,
                                  own_js_bits=detail["words"][n,n,j], other_js_bits=got[n], own_advantage_bits=delta[n]))
        for arm,matrix in models.items():
            donor,improve = assigned_improvement(matrix,np.arange(len(i)))
            for n,x in enumerate(i):
                subjects.append(dict(subject=PEOPLE[x],native_rate=rate,representation=arm,
                                     own_js_bits=matrix[n,n],other_js_bits=donor[n],own_advantage_bits=improve[n]))
    return assignments,pd.DataFrame(cells),pd.DataFrame(subjects),roster,maps,pd.DataFrame(seeds)


def family_profiles(support, ids, shapes):
    trail, exemplars = [], {}
    for word, session in product(range(K),range(2)):
        persons = []
        counts = []
        for subj in range(len(PEOPLE)):
            selected = support[subj,session] & (ids[subj,session,...,0] == word)
            wave = shapes[subj,session][selected]
            if len(wave):
                counts.append(len(wave))
                persons.append(wave.mean(axis=0))
        example = np.array(persons).reshape(-1,SAMPLES,2)
        exemplars[word,session] = example
        trail.append(dict(word=word,session=SESSIONS[session],people=len(persons),clips=sum(counts)))
    return pd.DataFrame(trail),exemplars


def render(people, maps, families, prototypes):
    import matplotlib.pyplot as plt

    if len(people):
        wide=people.pivot(index="subject",columns="representation",values="own_advantage_bits")
        fig,ax=plt.subplots(figsize=(8.6,4.4),layout="constrained")
        for name,label in (("words","Learned 16 shape words"),("simple","Fixed slope/roughness states")):
            ax.plot(wide.index,wide[name], "o-",label=label)
        ax.axhline(0,color=".6",lw=.8)
        ax.set(xlabel="Matched public participant",ylabel="Other minus own JS divergence (bits)",
               title="CMx mental arithmetic · session 01 versus session 03")
        ax.legend()
        fig.savefig(OUT/"people.png",dpi=200)
        plt.close(fig)
        fig, axes=plt.subplots(2,len(maps),squeeze=False,figsize=(4.5*len(maps),7.5),layout="constrained")
        for col,(rate,(i,models)) in enumerate(maps.items()):
            labels=[PEOPLE[x] for x in i]
            for row,name in enumerate(("words","simple")):
                mat=models[name]
                ax=axes[row,col]
                z=ax.imshow(mat,vmin=0,vmax=max(np.max(m[name]) for _,m in maps.values()),cmap="viridis")
                ax.set(xticks=np.arange(len(i)),yticks=np.arange(len(i)),xticklabels=labels,yticklabels=labels,
                       xlabel="Session 03",ylabel="Session 01",
                       title=f"{rate} Hz · {'learned words' if name=='words' else 'fixed state'}")
                fig.colorbar(z,ax=ax,label="Base-2 JS divergence")
        fig.savefig(OUT/"pair_matrices.png",dpi=200)
        plt.close(fig)
    words=sorted(range(K),key=lambda w: sum(len(families[w,s]) for s in range(2)),reverse=True)[:4]
    fig, axes=plt.subplots(2,4,figsize=(11.4,5.5),layout="constrained")
    t=np.arange(SAMPLES)/10
    for j,word in enumerate(words):
        for color,ax in enumerate(axes[:,j]):
            ax.plot(t,prototypes[word,:,color],"k--",label="Frozen prototype")
            for session in range(2):
                wave=families[word,session]
                if len(wave):
                    ax.plot(t,wave[:,:,color].mean(0),color=f"C{session}",label=SESSIONS[session])
                    low,high=np.quantile(wave[:,:,color],[.25,.75],axis=0)
                    ax.fill_between(t,low,high,color=f"C{session}",alpha=.13)
            ax.set(title=f"Shape word {word}" if color==0 else None,ylabel=["HbO normalized","HbR normalized"][color],
                   xlabel="Seconds within optical clip")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3)
    fig.savefig(OUT/"shape_families.png",dpi=200)
    plt.close(fig)


def run(workers):
    os.environ.setdefault("MPLBACKEND","Agg")
    cfg, prior_cfg = config()
    if not (earlier.source.DATA / context.MANIFEST).is_file():
        raise ValueError("registered public context source has no completed local manifest")
    with owner_lock(OUT),threadpool_limits(limits=1):
        started=time.monotonic()
        history, transform, inherited_sha=trusted_v1()
        loader=ROOT / "src/data/cmx7_mm_context.py"
        source_manifest=earlier.source.DATA / context.MANIFEST
        identity=dict(protocol_sha256=file_sha256(CONFIG),runner_sha256=file_sha256(__file__),
                      source_v1_summary_sha256=inherited_sha,source_v2_manifest_sha256=file_sha256(source_manifest),
                      context_loader_sha256=file_sha256(loader),calibration_sha256=history["calibration_sha256"])
        ready=OUT/"summary.json"
        if ready.exists():
            saved=json.loads(ready.read_text())
            if saved["identity"]!=identity or any(file_sha256(OUT/k)!=v for k,v in saved["files"].items()):
                raise ValueError("retained repeat input or outputs changed")
            return
        books,_,_,source=earlier.frozen_models(prior_cfg)
        if history["source_models"]!=source:
            raise ValueError("frozen MA codebook digests differ from the retained first session")
        codecs={seed:books[seed]["factorized_fit_grid"] for seed in SEEDS}
        first, wave_first, first_rate=load_first(workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            new=list(pool.map(load_third,PEOPLE))
        rows,waves,rates_03,manifest,failure=zip(*new,strict=True)
        if any(s is not None and s!=identity["source_v2_manifest_sha256"] for s in manifest):
            raise ValueError("session 03 optical source manifest changed")
        ledger=pd.concat([first,*rows],ignore_index=True).drop(columns=["first_sample_s"])
        ledger.to_csv(OUT/"opportunities.csv",index=False)
        rates=np.array([(first_rate.get(p,0),r or 0) for p,r in zip(PEOPLE,rates_03,strict=True)])
        wave,valid=assemble(ledger,np.concatenate([wave_first,*waves]))
        if not valid.any():
            raise ValueError("no scored optical opportunities")
        codes,shapes,prototypes=encode(wave,valid,codecs,transform)
        assignments,cells,people,roster,masks,seed_rows=blocks(cfg,rates,valid,codes)
        cells.to_csv(OUT/"paired_support.csv",index=False)
        people.to_csv(OUT/"people.csv",index=False)
        seed_rows.to_csv(OUT/"seed_people.csv",index=False)
        # Family descriptions pool eligible recordings without reading identities from topology.
        families,contours=family_profiles(valid,codes["words"],shapes)
        families.to_csv(OUT/"families.csv",index=False)
        render(people,masks,contours,prototypes[SEEDS[0]])
        files={f.name:file_sha256(f) for f in sorted(OUT.iterdir())
               if f.is_file() and f.suffix in (".csv",".png")}
        results,draws=evaluate(assignments) if assignments else (dict(matchings=0,metrics={}),None)
        if draws is not None:
            pd.DataFrame(draws,columns=["words","simple","words_minus_simple"]).to_csv(OUT/"permutations.csv",index=False)
            files["permutations.csv"]=file_sha256(OUT/"permutations.csv")
        summary=dict(status="completed",experiment_id=cfg["experiment_id"],identity=identity,source_models=source,
                     calibrated_people=len(earlier.CALIBRATION),evaluation=cfg["evaluation"],files=files,
                     planned_opportunities=len(ledger),scored_optical_opportunities=int(valid.sum()),
                     paired_rate_blocks=roster, planned_people=len(PEOPLE),
                     alignment={str(seed):align_words(codecs[seed].shapes,codecs[SEEDS[0]].shapes).tolist() for seed in SEEDS},
                     aligned_agreement_by_session={session:float(np.mean([
                         np.mean(codes["words"][:,j,...,a][valid[:,j]] == codes["words"][:,j,...,b][valid[:,j]])
                         for a,b in ((0,1),(0,2),(1,2))])) if valid[:,j].any() else None
                         for j,session in enumerate(SESSIONS)},
                     matched_people=sum(row["people"] for row in roster if row["status"]=="scored"),
                     recorded_rates={p: {s:int(r) or None for s,r in zip(SESSIONS,pair,strict=True)}
                                     for p,pair in zip(PEOPLE,rates,strict=True)},
                     unavailable_session03={p:f for p,f in zip(PEOPLE,failure,strict=True) if f is not None},
                     elapsed_s=time.monotonic()-started,**results)
        earlier.source.atomic_json(ready,summary)
        print(json.dumps(dict(metrics=results,people=summary["matched_people"],seconds=summary["elapsed_s"])),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=3)
    parser.add_argument("stage",choices=("check","run"))
    args=parser.parse_args()
    config() if args.stage=="check" else run(args.workers)
