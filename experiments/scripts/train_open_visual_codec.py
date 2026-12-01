"""Test equal-rate frozen Hb waveform codecs in the Visual acquisition."""
import argparse
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import yaml

import train_open_hb_shape as parent
from run_dual_component_tokenizer import owner_lock
from src.data.clean_physiology_cache import CleanPhysiologyCacheIndex
from src.data.downstream_input_cache import DownstreamInputDataset
from src.data.registry import get_dataset_registration
from src.data.unified_physiology import load_cached_fnirs_record
from src.utils.io import file_sha256, save_npz_atomic

ROOT = parent.fixed.ROOT
CONFIG = parent.CONFIG.with_name("open_visual_codec_v1.yaml")
OUT = parent.OUTPUT.with_name("visual_codec")
MEASUREMENT = ROOT / "data/cache/physiology_semantic_clean_v6"
PLAN = ROOT / "data/cache/physiology_downstream_v2"
DATASET = "visual_cognitive_motivation"
UNIT = f"relative:{DATASET}"
SPLITS = ("train", "validation")
SOURCES = ("mental_arithmetic", "wg", "target")
ARMS = ("local", "whole_residual", "shape_residual")
CONDITIONS = ("RR", "RF", "FR", "FF")
GROUP = ["subject", "part", "probe", "site"]
RATE, WIDTH = 10, 60


def json_read(path):
    return json.loads(path.read_text())


def json_write(path, payload):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def config():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-VISUAL-CODEC-v1"
            or cfg["source"] != parent.CONFIG.name or ROOT / cfg["output"] != OUT
            or ROOT / cfg["measurement"] != MEASUREMENT or ROOT / cfg["plan"] != PLAN
            or cfg["scope"]["dataset"] != DATASET or tuple(cfg["scope"]["splits"]) != SPLITS
            or cfg["scope"]["test"] != "forbidden" or cfg["scope"]["protected"] != "forbidden"
            or cfg["coordinates"]["units"] != UNIT or cfg["coordinates"]["rate_hz"] != RATE
            or cfg["coordinates"]["support_seconds_from_native_picture_onset"] != [0, 6]
            or tuple(cfg["sources"]) != SOURCES or tuple(cfg["arms"]) != ARMS
            or tuple(cfg["seeds"]) != parent.SEEDS or cfg["bits_per_clip_per_site"] != parent.codec.CLIP_BITS
            or get_dataset_registration(DATASET).dataset_id != DATASET):
        raise ValueError("Visual design changed")
    return cfg


@dataclass(frozen=True)
class VisualRecord:
    subject: str
    part: str
    probe: str

    @property
    def native_group(self):
        return self.subject if self.part == "SinglePart" else f"{self.subject}_{self.part}"


def split_record(record):
    match = re.fullmatch(r"(S\d{2})(?:_(Part[12]))?_(Probe[12])", record)
    return VisualRecord(match[1], match[2] or "SinglePart", match[3]) if match else None


def scope_reader(split, reader):
    if split not in SPLITS or reader.schema != "physiology_downstream_input_v2":
        raise ValueError("only ordinary Visual train and validation may be opened")
    parts = reader.plan["subject_partitions"][DATASET]
    membership = {name: set(ids) for name, ids in parts.items()}
    if any(membership[a] & membership[b] for a, b in combinations(membership, 2)):
        raise ValueError("Visual subject split overlaps")
    sample_ids, dependencies = set(), {}
    for row in reader.samples:
        identity = split_record(row["record"])
        event = row["event"]
        if (row["split"] != split or row["dataset"] != DATASET or row["task"] != DATASET
                or row["subject"] not in membership[split] or row["id"] in sample_ids or identity is None
                or identity.subject != row["subject"] or (identity.subject, identity.part) == ("S06", "Part1")
                or row["condition"] not in CONDITIONS or event["alignment_role"] != "paired_eeg_fnirs_marker"
                or event["label"] != row["condition"] or event["join_key"] != row["join_key"]
                or event["metadata"]["mark"] != 1 or event["metadata"]["event_role"] != "stimulus_onset"
                or not np.isfinite(event["eeg_time_ms"]) or not np.isfinite(event["fnirs_time_ms"])
                or row["dependency_id"] != f"{DATASET}|{identity.subject}|{identity.native_group}|eeg_event_ms={event['eeg_time_ms']:.6f}"
                or row["partial"] or row["supported_seconds"] != 30 or row["target_event_time_s"] != 5
                or not np.isclose(row["hb_start_s"] + 5, event["fnirs_time_ms"] / 1000, rtol=0, atol=1e-8)):
            raise ValueError("unapproved Visual event, participant, split or clock")
        sample_ids.add(row["id"])
        signature = (row["subject"], identity.part, event["eeg_time_ms"], row["condition"])
        by_probe = dependencies.setdefault(row["dependency_id"], {})
        if identity.probe in by_probe or (by_probe and next(iter(by_probe.values())) != signature):
            raise ValueError("paired probe views disagree on native event identity")
        by_probe[identity.probe] = signature
    if {row["subject"] for row in reader.samples} != membership[split]:
        raise ValueError("registered Visual participants are missing")
    return sample_ids, dependencies


def record_support(sample, index, downstream):
    found = index.records_by_join_key.get(sample["join_key"], [])
    if len(found) != 1:
        raise ValueError("expected one compact Visual measurement record")
    record = found[0]
    mod = record.manifest
    names = mod["measurement"]["fnirs_channel_names"]
    selection = mod["fnirs_selection"]
    paired_names = [f"CH{i+1}_{color}" for i in selection["retained_pair_indices"] for color in parent.COLORS]
    if (record.dataset_id != DATASET or record.canonical_subject_id != sample["subject"]
            or record.base_record_id != sample["record"] or selection["schema"] != "visual_device_exclusion_v1"
            or names != paired_names or selection["retained_names"] != names
            or selection != downstream.manifest["fnirs_selection"]
            or mod["measurement"]["fnirs_preprocessing_state"]["canonical_unit"] != UNIT):
        raise ValueError("Visual device-admitted paired channel identity changed")
    # Prevent passing an index whose admitted record points outside the intended measurement root.
    if not record.npz_path.resolve().is_relative_to(MEASUREMENT.resolve()):
        raise ValueError("Visual record escapes the measurement root")
    return record


def clip_starts(onsets, available_samples):
    if not np.isfinite(onsets).all() or np.any(np.diff(onsets) < 0):
        raise ValueError("Visual pictures must occur in native time order")
    starts = np.rint(onsets * RATE).astype(int)
    keep = np.zeros(len(onsets), dtype=bool)
    previous_stop = 0
    for i, start in enumerate(starts):
        if start >= previous_stop and start + WIDTH <= available_samples:
            keep[i] = True
            previous_stop = start + WIDTH
    return starts, keep


def read_visual(index, split):
    if split not in SPLITS:
        raise ValueError("Visual test and protected data are outside this study")
    reader = DownstreamInputDataset(PLAN, split=split, task=DATASET)
    ids, dependencies = scope_reader(split, reader)
    by_record = {}
    for row in reader.samples:
        by_record.setdefault(row["join_key"], []).append(row)
    approved = [(record_support(rows[0], index, reader.records[key]), rows)
                for key, rows in sorted(by_record.items())]
    waves, ledger, failures = [], [], []
    for record, rows in approved:
        opt = load_cached_fnirs_record(ROOT, record)
        if opt["sample_rate_hz"] != RATE or opt["provenance"]["output_unit"] != UNIT:
            raise ValueError("wrong unscaled Visual relative coordinate")
        rows.sort(key=lambda row: (row["event"]["fnirs_time_ms"], row["id"]))
        onset_times = np.array([row["event"]["fnirs_time_ms"] for row in rows]) / 1000
        starts, temporal = clip_starts(onset_times, len(opt["values"]))
        site_names = [name.rsplit("_", 1)[0] for name in opt["channel_names"][::2]]
        record_name = split_record(record.base_record_id)
        for i, row in enumerate(rows):
            sample_positions = slice(starts[i], starts[i]+WIDTH)
            observed = opt["values"][sample_positions]
            mask = opt["valid_mask"][sample_positions]
            attrs = dict(split=split, subject=row["subject"], part=record_name.part, probe=record_name.probe,
                         record=row["record"], id=row["id"],
                         dependency=row["dependency_id"], condition=row["condition"], native_onset_s=onset_times[i],
                         actual_start_sample=int(starts[i]), eeg_onset_s=row["event"]["eeg_time_ms"]/1000)
            for pos, site in enumerate(site_names):
                if not temporal[i]:
                    failures.append(dict(attrs, site=site, reason="overlap_or_incomplete_support"))
                    continue
                if not (mask[:,pos].all() and np.isfinite(observed[:,pos]).all()):
                    failures.append(dict(attrs, site=site, reason="invalid_or_missing_pair"))
                    continue
                waves.append(observed[:,pos].copy())
                ledger.append(dict(attrs, site=site))
    meta = pd.DataFrame(ledger)
    if meta.empty or meta.subject.nunique() != len(reader.plan["subject_partitions"][DATASET][split]):
        raise ValueError("every registered person requires nonempty observed Hb clips")
    census = dict(registered_probes=len(approved), registered_pictures=len(dependencies),
                  registered_probe_event_views=len(ids), usable_probe_event_views=meta.id.nunique(),
                  unique_usable_pictures=meta.dependency.nunique(), usable_site_clips=len(meta), failure_site_clips=len(failures),
                  people=meta.subject.nunique())
    return meta, np.asarray(waves), pd.DataFrame(failures), census


def weights(meta):
    weight = np.ones(len(meta))
    for i, key in enumerate(GROUP):
        weight /= meta.groupby(GROUP[:i], sort=False)[key].transform("nunique") if i else meta[key].nunique()
    weight /= meta.groupby(GROUP, sort=False).id.transform("size")
    np.testing.assert_allclose(weight.sum(), 1.)
    return weight


def moments(values, weight):
    location = np.average(values.mean(1), axis=0, weights=weight)
    variance = np.average(np.square(values-location).mean(1), axis=0, weights=weight)
    if values.shape[1:] != (WIDTH, 2) or not np.all(np.isfinite(variance) & (variance > 0)):
        raise ValueError("a training color has degenerate measurement spread")
    return location, np.sqrt(variance)


def gain_to_source(visual_sd, source_sd):
    return np.sqrt(np.square(source_sd).sum()/np.square(visual_sd).sum())


def source_models():
    summary = json_read(parent.OUTPUT / "summary.json")
    parent.verify_completed(summary)
    cfg, identity, training = parent.read_panel("train")
    models, receipts = {}, {}
    for source, seed in product(SOURCES[:-1], parent.SEEDS):
        checkpoint = parent.checkpoint_path(source, seed)
        models[source, seed] = parent.get_fits(checkpoint, parent.provenance(cfg, identity, training[source][-1]))
        receipts[f"{source}/{seed}"] = file_sha256(checkpoint/"models.npz")
    return models, receipts, cfg["training"]


def fit_visual(meta, values, train, out):
    weight = weights(meta)
    path = out / "target_models.npz"
    if not path.exists():
        fields, sizes = {}, {}
        for seed, mode in product(parent.SEEDS, ARMS):
            model, history = parent.codec.HBCodec.fit(values, weight, mode, seed, train["max_iterations_per_book"],
                                                      train["extra_coarse_centered_loss_weight"])
            sizes[f"{seed}/{mode}"] = dict(history=history, coefficients=model.coarse.size+model.local.size)
            for key in ("location","scale","coarse","local","shape_weight"):
                fields[f"{seed}_{mode}_{key}"] = getattr(model,key)
        json_write(out / "target_fit.json", sizes)
        save_npz_atomic(path, **fields)
    result = {}
    with np.load(path, allow_pickle=False) as data:
        for seed in parent.SEEDS:
            result["target", seed] = {mode: parent.codec.HBCodec(mode, *[data[f"{seed}_{mode}_{key}"]
                                        for key in ("location","scale","coarse","local","shape_weight")]) for mode in ARMS}
    return result


def aggregate(meta, values, extra=()):
    frame = meta[GROUP].assign(**values)
    features = list(values)
    for i in (4, 3, 2, 1):
        frame = frame.groupby(GROUP[:i], sort=False, as_index=False)[features].mean()
    return frame.assign(**dict(extra))


def slopes(values):
    t = (np.arange(WIDTH)-(WIDTH-1)/2)/RATE
    return (t @ values) / (t @ t)


def condition_effect(meta, measured, predicted, source, seed, arm):
    data = meta[GROUP+["condition"]].copy()
    results = []
    for c, color in enumerate(parent.COLORS):
        data["raw"], data["decoded"] = measured[:,c], predicted[:,c]
        grouped = data.groupby(GROUP+["condition"], sort=False)[["raw", "decoded"]].agg(["mean","size"]).unstack()
        for a,b in (("RR","RF"),("FR","FF")):
            keep = grouped[("raw","size",a)].ge(5) & grouped[("raw","size",b)].ge(5)
            sub = grouped.loc[keep]
            point = sub.index.to_frame(index=False)
            if point.empty:
                continue
            values = {w: (sub[(w,"mean",a)]-sub[(w,"mean",b)]).to_numpy()
                      for w in ("raw","decoded")}
            counts = point.groupby("subject",sort=False).size()
            point = aggregate(point, values).assign(source=source, seed=seed, arm=arm, color=color,
                                                    contrast=f"{a}-{b}")
            point["site_parts"] = point.subject.map(counts)
            results.append(point)
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def family_alignment(meta, words, model_group, source):
    records = []
    strata = meta.groupby(GROUP+["condition"], sort=False).indices
    for first, second in combinations(parent.SEEDS, 2):
        for arm in ARMS[1:]:
            a, b = [model_group[source, seed][arm].prototypes() for seed in (first,second)]
            i,j = linear_sum_assignment(cdist(a.reshape(len(a),-1),b.reshape(len(b),-1),"sqeuclidean"))
            mapping = np.empty(len(i), dtype=int)
            mapping[j] = i
            first_words, second_words = words[source, first, arm], mapping[words[source, second, arm]]
            for key, samples in strata.items():
                if len(samples) < 2:
                    continue
                left,right = first_words[samples],second_words[samples]
                observed = np.sum(left==right)
                chance = np.bincount(left,minlength=len(i)) @ np.bincount(right,minlength=len(i))/len(samples)
                records.append(dict(subject=key[0], part=key[1], probe=key[2], site=key[3], condition=key[4],
                                    source=source, arm=arm, seed_a=first, seed_b=second, n=len(samples),
                                    agreement=observed/len(samples), chance=chance/len(samples)))
    return pd.DataFrame(records)


def contrast_table(people):
    columns = ["wave_nmse", "centered_nmse", "level_nmse", "slope_mse", "boundary_step_mse", "native_rmse"]
    data = people.groupby(["source","subject","color","arm"], as_index=False)[columns].mean()
    rows = []
    for (source,color), part in data.groupby(["source","color"]):
        wide = part.pivot(index="subject",columns="arm",values=columns)
        for metric, arm in product(columns, ARMS[1:]):
            ref, val = wide[metric,"local"],wide[metric,arm]
            delta = ref-val
            rows.append(dict(source=source, color=color, metric=metric, arm=arm, local=ref.mean(), candidate=val.mean(),
                             gain=delta.mean(), positive=int((delta>0).sum()), people=len(delta)))
    return pd.DataFrame(rows)


def plots(meta, actual, points, scores, target_scale):
    import matplotlib.pyplot as plt

    n = len(meta)
    err = np.mean([np.mean(np.square((v["local"]-actual)/target_scale), axis=(1,2))
                   for (source, _), v in points.items() if source in SOURCES[:-1]], axis=0)
    rng = np.random.default_rng(672)
    random = int(rng.integers(1,n))
    err[[0,random]] = -1
    choices = list(zip(("Fixed", "Random", "Difficult"), (0,random,int(err.argmax())), strict=True))
    fig, axes = plt.subplots(3,2, figsize=(10.4,7.6), layout="constrained")
    t=np.arange(WIDTH)/RATE
    samples=[]
    for (name, idx), axs in zip(choices,axes,strict=True):
        row=meta.iloc[idx]
        samples.append(dict(case=name,index=idx,**row.to_dict()))
        for c,ax in enumerate(axs):
            ax.plot(t,actual[idx,:,c],label="Measured",color="black",lw=2)
            for origin,arm,label,style,color in (
                    ("mental_arithmetic","local","MA local","--","#bc5520"),
                    ("mental_arithmetic","whole_residual","MA whole","-","#284fa1"),
                    ("wg","whole_residual","WG whole","-","#158169"),
                    ("target","whole_residual","Visual-trained whole",":","#743994")):
                ax.plot(t,points[origin,parent.SEEDS[0]][arm][idx,:,c],label=label,color=color,ls=style)
            for edge in (2,4):
                ax.axvline(edge,color=".85",lw=.7)
            ax.set(xlabel="Seconds after picture onset",ylabel="Visual relative Hb",
                   title=f"{name} · {row.subject} {row.part} {row.probe} {row.site} · {parent.COLORS[c]}")
            ax.grid(alpha=.18)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,frameon=False)
    fig.savefig(OUT/"waveforms.png",dpi=210)
    plt.close(fig)
    people=scores.groupby(["source","subject","color","arm"],as_index=False).wave_nmse.mean()
    fig, axes=plt.subplots(2,3,figsize=(10.6,6.0),layout="constrained")
    for ci,color in enumerate(parent.COLORS):
        for si, source in enumerate(SOURCES):
            ax=axes[ci,si]
            data=people.query("source == @source and color == @color").pivot(index="subject",columns="arm",values="wave_nmse")
            for person,item in data.iterrows():
                ax.plot(["Local","Whole","Shape"],item[list(ARMS)],marker="o",label=person)
            ax.set(ylabel="Waveform MSE / training variance",title=f"{source.replace('_',' ')} · {color}")
            ax.grid(alpha=.22)
    axes[0,0].legend()
    fig.savefig(OUT/"people.png",dpi=210)
    plt.close(fig)
    return samples


def run():
    config()
    started = time.monotonic()
    with owner_lock(OUT), threadpool_limits(limits=2):
        checks = [MEASUREMENT/"verification.json", PLAN/"verification.json"]
        ver, downstream = map(json_read, checks)
        if (ver["status"] != "passed" or not ver["exact_usable_measurement_selection"]
                or downstream["status"] != "passed"):
            raise ValueError("Visual corrected compact measurements and event plan must be verified")
        index = CleanPhysiologyCacheIndex(MEASUREMENT)
        if index.cache_manifest.get("measurement_cache_version") != "physiology_semantic_clean_v6":
            raise ValueError("wrong Visual measurement build")
        models, receipts, parent_train = source_models()
        identity = {str(path.relative_to(ROOT)): file_sha256(path) for path in (
            Path(__file__),CONFIG,*checks,MEASUREMENT/"cache_manifest.json",PLAN/"input_plan.json",
            Path(parent.__file__), Path(parent.codec.__file__))}
        if (OUT/"resolved_runtime.json").exists() and json_read(OUT/"resolved_runtime.json") != dict(identity=identity, sources=receipts):
            raise ValueError("Visual source or implementation changed")
        json_write(OUT/"resolved_runtime.json",dict(identity=identity,sources=receipts))
        if (OUT/"summary.json").is_file():
            return
        fit_meta, fit, train_fails, fit_census = read_visual(index,"train")
        loc, sd = moments(fit,weights(fit_meta))
        models.update(fit_visual(fit_meta,fit,parent_train,OUT))
        calibration={}
        for source in SOURCES:
            m = models[source,parent.SEEDS[0]]["local"]
            if source == "target":
                mul, offset = 1., np.zeros(2)
            else:
                mul = gain_to_source(sd,m.scale)
                offset = m.location - mul*loc
            calibration[source]=(mul,offset)
        print("Visual codebooks and train-only affine mappings ready",flush=True)
        meta, actual, held_fails, held_census = read_visual(index,"validation")
        pd.concat([train_fails,held_fails],ignore_index=True).to_csv(OUT/"failed_clips.csv",index=False)
        pd.concat([fit_meta,meta],ignore_index=True).to_csv(OUT/"clip_ledger.csv.gz",index=False)
        all_scores, outcomes, ids, predictions, effects = [], [], {}, {}, []
        for source, seed in product(SOURCES,parent.SEEDS):
            gain, offset = calibration[source]
            np.testing.assert_array_equal(models[source,seed]["local"].scale, models[source,parent.SEEDS[0]]["local"].scale)
            adapted = actual * gain + offset
            views={}
            for arm in ARMS:
                model = models[source, seed][arm]
                hard = model.encode(adapted)
                prediction = (model.decode(hard)["full"]-offset)/gain
                values = parent.score_shapes(actual,prediction,sd)
                for i,color in enumerate(parent.COLORS):
                    fields={k:v[:,i] for k,v in values.items()}
                    view=aggregate(meta,fields,[("color",color),("seed",seed),("source",source),("arm",arm)])
                    view["native_rmse"]=np.sqrt(view.pop("native_mse"))
                    all_scores.append(view)
                effects.append(condition_effect(meta,slopes(actual),slopes(prediction),source,seed,arm))
                views[arm] = prediction
                if arm != "local":
                    ids[source,seed,arm] = hard[:,0]
                outcomes.append(dict(source=source,seed=seed,arm=arm, **parent.usage(
                    hard if arm=="local" else hard[:,0], 16 if arm=="local" else 64)))
            predictions[source,seed] = views if seed == parent.SEEDS[0] else {"local": views["local"]}
        all_scores=pd.concat(all_scores,ignore_index=True)
        all_scores.to_csv(OUT/"people.csv",index=False)
        contrasts=contrast_table(all_scores)
        contrasts.to_csv(OUT/"contrasts.csv",index=False)
        pd.DataFrame(outcomes).to_csv(OUT/"usage.csv",index=False)
        pd.concat(effects,ignore_index=True).to_csv(OUT/"condition_slopes.csv",index=False)
        families=pd.concat([family_alignment(meta,ids,models,source) for source in SOURCES],ignore_index=True)
        families.groupby(["source","subject","arm","seed_a","seed_b"],as_index=False)[["agreement","chance","n"]].mean().to_csv(
            OUT/"families.csv",index=False)
        cases=plots(meta,actual,predictions,all_scores,sd)
        case_idx=[row["index"] for row in cases]
        save_npz_atomic(OUT/"cases.npz", measured=actual[case_idx],
                        **{f"{src}_{arm}":out[case_idx] for (src,seed), rec in predictions.items() if seed == parent.SEEDS[0] for arm,out in rec.items()})
        pd.DataFrame(cases).to_csv(OUT/"cases.csv",index=False)
        data=dict(status="completed",experiment_id="TK-OPEN-VISUAL-CODEC-v1",source=identity,
                  receipts=receipts, clips={"train":fit_census,"validation":held_census},
                  visual_training_location=loc.tolist(),visual_training_sd=sd.tolist(),
                  mapped={k:{"shared_gain":v[0],"per_color_offset":v[1].tolist()} for k,v in calibration.items()},
                  independent_acquisition=True, reused_public_development=True,
                  people=sorted(meta.subject.unique()),
                  primary=contrasts.query("metric in ['wave_nmse','centered_nmse']").to_dict("records"),
                  case_files=["cases.csv","cases.npz","waveforms.png"],elapsed_s=time.monotonic()-started,
                  affinity=sorted(os.sched_getaffinity(0)))
        json_write(OUT/"summary.json",data)
        print(contrasts.query("metric in ['wave_nmse','centered_nmse']").round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","run"))
    run() if p.parse_args().action=="run" else config()
