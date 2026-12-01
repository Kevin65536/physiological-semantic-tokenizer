"""Test how frozen Hb codecs redistribute error as color gain changes."""
from itertools import product
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import train_open_visual_codec as previous
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic

CONFIG = previous.CONFIG.with_name("open_visual_codec_scale_v1.yaml")
OUT = previous.OUT.with_name("visual_codec_scale")
SOURCES = previous.SOURCES[:2]
ARMS = previous.ARMS[:2]


def color_gains(source_sd, target_sd, interpolation):
    if not 0 <= interpolation <= 1 or not np.all(np.asarray([source_sd, target_sd]) > 0):
        raise ValueError("positive training scales and calibration in [0, 1] required")
    shared = previous.gain_to_source(target_sd, source_sd)
    return shared * np.power((source_sd / target_sd) / shared, interpolation)


def compare(people):
    metrics = ["wave_nmse", "centered_nmse", "slope_mse"]
    averaged = people.groupby(["source", "calibration", "subject", "color", "arm"], as_index=False)[metrics].mean()
    pooled = averaged.groupby(["source", "calibration", "subject", "arm"], as_index=False)[metrics].mean().assign(
        color="equal-color mean"
    )
    averaged = pd.concat([averaged, pooled], ignore_index=True)
    results = []
    for key, frame in averaged.groupby(["source", "color", "calibration"]):
        for arm, metric in product(ARMS, metrics):
            point = frame.loc[frame.arm.eq(arm), ["subject", metric]].set_index("subject")[metric]
            if key[-1] == 0:
                continue
            ref = averaged[(averaged.source == key[0]) & (averaged.color == key[1])
                           & (averaged.calibration == 0) & averaged.arm.eq(arm)].set_index("subject")[metric]
            gain = ref - point
            results.append(dict(source=key[0], color=key[1], calibration=key[2], arm=arm, metric=metric,
                                shared=ref.mean(), candidate=point.mean(), gain=gain.mean(),
                                positive_people=int((gain>0).sum()), people=len(gain)))
    return averaged, pd.DataFrame(results)


def render(frame, measured, samples, difficult):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), layout="constrained", sharex=True)
    for ax, (source, color) in zip(axes.ravel(), product(SOURCES, previous.parent.COLORS), strict=True):
        block = frame[(frame.source == source) & (frame.color == color)]
        block = block.pivot(index="calibration", columns=["subject", "arm"], values="wave_nmse")
        for person in block.columns.get_level_values(0).unique():
            values = block[person]
            line, = ax.plot(values.index, values["whole_residual"], marker="o", label=person)
            ax.plot(values.index, values["local"], ls="--", lw=1.15, color=line.get_color())
        ax.set(title=f"{source.replace('_', ' ')} · {color}", ylabel="Waveform MSE / training variance",
               xlabel="Calibration from shared (0) to per-color (1)")
        ax.grid(alpha=.2)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("Visual held people · solid six-second whole · dashed two-second local · separate y-axis scales")
    fig.savefig(OUT/"calibration_people.png", dpi=210)
    plt.close(fig)
    fig,axes = plt.subplots(2, 2, figsize=(9,5.6), layout="constrained", sharex=True)
    t = np.arange(60) / 10
    for ax, (source, color) in zip(axes.ravel(), product(SOURCES, previous.parent.COLORS), strict=True):
        idx = previous.parent.COLORS.index(color)
        ax.plot(t, measured[:,idx], c="k",label="Measured")
        for interp, style, label in ((0.0, "--", "Shared gain"), (1.0, "-", "Per-color gain")):
            ax.plot(t,samples[source,interp][:,idx],ls=style,label=label)
        for x in (2,4):
            ax.axvline(x,c=".85",lw=.8)
        ax.grid(alpha=.15)
        ax.set(title=f"{source.replace('_',' ')} · {color}",ylabel="Visual relative Hb",
               xlabel="Seconds from picture onset")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle(f"Hardest registered clip · {difficult.subject} {difficult.part} {difficult.probe} {difficult.site}"
                 f" · whole codec · seed {previous.parent.SEEDS[0]}")
    fig.savefig(OUT/"calibration_case.png",dpi=210)
    plt.close(fig)


def run():
    config = yaml.safe_load(CONFIG.read_text())
    changes = config["lambda"]
    if (config["experiment_id"] != "TK-OPEN-VISUAL-CODEC-SCALE-v1" or config["predecessor"] != previous.CONFIG.name
            or previous.ROOT / config["output"] != OUT or changes != [0, .5, 1]):
        raise ValueError("unexpected Visual calibration design")
    summary_path = previous.OUT / "summary.json"
    parent_summary = previous.json_read(summary_path)
    for path, digest in parent_summary["source"].items():
        if file_sha256(previous.ROOT / path) != digest:
            raise ValueError("Visual parent source changed")
    if parent_summary["status"] != "completed":
        raise ValueError("completed Visual v1 evidence required")
    started = time.monotonic()
    with owner_lock(OUT), threadpool_limits(limits=2):
        inputs = {
            str(p.relative_to(previous.ROOT)): file_sha256(p) for p in
            (CONFIG,Path(__file__),summary_path,previous.OUT/"clip_ledger.csv.gz",previous.OUT/"people.csv")
        }
        if (OUT/"resolved.json").exists() and previous.json_read(OUT/"resolved.json") != inputs:
            raise ValueError("Visual scale run input changed")
        previous.json_write(OUT/"resolved.json",inputs)
        if (OUT/"summary.json").is_file():
            return
        models, receipts, _ = previous.source_models()
        if receipts != parent_summary["receipts"]:
            raise ValueError("old MA/WG codebook checkpoint identities changed")
        loc = np.asarray(parent_summary["visual_training_location"])
        sd = np.asarray(parent_summary["visual_training_sd"])
        meta, measured, _, census = previous.read_visual(previous.CleanPhysiologyCacheIndex(previous.MEASUREMENT),"validation")
        ledger = pd.read_csv(previous.OUT/"clip_ledger.csv.gz",dtype={"site":str})
        keys = ["id", "site", "actual_start_sample"]
        pd.testing.assert_frame_equal(meta[keys],ledger.loc[ledger.split.eq("validation"),keys].reset_index(drop=True))
        cases = pd.read_csv(previous.OUT/"cases.csv")
        difficult = cases.loc[cases.case.eq("Difficult")].iloc[0]
        case_index = int(difficult["index"])
        scored, samples, mappings = [], {}, []
        for source, seed, interpolation in product(SOURCES, previous.parent.SEEDS, changes):
            local = models[source,seed]["local"]
            gain = color_gains(local.scale, sd, interpolation)
            offset = local.location.astype(float) - gain * loc
            if seed == previous.parent.SEEDS[0]:
                mappings.append(dict(source=source,calibration=interpolation,gain=gain.tolist(),offset=offset.tolist()))
            x = measured * gain + offset
            for arm in ARMS:
                model = models[source,seed][arm]
                restored = (model.decode(model.encode(x))["full"]-offset)/gain
                scores = previous.parent.score_shapes(measured,restored,sd)
                for ci,color in enumerate(previous.parent.COLORS):
                    fields={name: values[:,ci] for name,values in scores.items()}
                    scored.append(previous.aggregate(meta,fields,[("source",source),("seed",seed),("arm",arm),
                                                                   ("color",color),("calibration",interpolation)]))
                if seed == previous.parent.SEEDS[0] and arm == "whole_residual":
                    samples[source,interpolation] = restored[case_index]
        people = pd.concat(scored,ignore_index=True)
        index = ["source","seed","subject","color","arm"]
        legacy = pd.read_csv(previous.OUT/"people.csv").query("source != 'target' and arm != 'shape_residual'")
        a = people.query("calibration == 0").set_index(index).sort_index()[["wave_nmse","centered_nmse","slope_mse"]]
        b = legacy.set_index(index).sort_index()[a.columns]
        pd.testing.assert_index_equal(a.index,b.index)
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-10)
        aggregate, gains = compare(people)
        people.to_csv(OUT/"seed_people.csv",index=False)
        aggregate.to_csv(OUT/"people.csv",index=False)
        gains.to_csv(OUT/"contrasts.csv",index=False)
        save_npz_atomic(OUT/"case.npz",measured=measured[case_index],
                        **{f"{s}_{c}": x for (s,c),x in samples.items()})
        render(aggregate, measured[case_index], samples, difficult)
        previous.json_write(OUT/"summary.json",dict(status="completed",experiment_id=config["experiment_id"],
                            identity=inputs,declared_census=census,mappings=mappings,
                            selection="No held calibration selection",
                            shared_replay_error=float(np.abs(a-b).max().max()),
                            comparisons=gains.query("metric == 'wave_nmse'").to_dict("records"),
                            elapsed_s=time.monotonic()-started))


if __name__ == "__main__":
    run()
