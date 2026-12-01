"""Replay exactly matched parameter/rate Hb dictionaries in Visual."""
from dataclasses import fields
from itertools import product
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import fit_open_visual_codec_scale as calibration
import open_codec_budget_v1 as budget
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic

visual = calibration.previous
CONFIG = visual.CONFIG.with_name("open_visual_codec_budget_v1.yaml")
OUT = visual.OUT.with_name("visual_codec_budget")
ARMS = (*calibration.ARMS, *budget.NEW_ARMS)


def add_budget_models(original, budget_summary):
    receipts = {}
    for source, seed, arm in product(calibration.SOURCES, visual.parent.SEEDS, budget.NEW_ARMS):
        path = budget.OUT / "fits" / source / str(seed) / arm
        receipt = visual.json_read(path/"done.json")
        checkpoint = path/"model.npz"
        if (receipt["status"] != "completed" or receipt["coefficients"] != 640
                or receipt["setup"]["identity"] != budget_summary["identity"]
                or receipt["setup"]["task"] != source or receipt["setup"]["seed"] != seed
                or receipt["setup"]["arm"] != arm or receipt["sha256"] != file_sha256(checkpoint)):
            raise ValueError("frozen codec budget checksum or identity changed")
        with np.load(checkpoint, allow_pickle=False) as saved:
            model = budget.budget.BudgetHBCodec(**{f.name:saved[f.name] for f in fields(budget.budget.BudgetHBCodec)})
        ref = original[source,seed]["local"]
        np.testing.assert_array_equal(model.scale,ref.scale)
        np.testing.assert_array_equal(model.location,ref.location)
        original[source,seed][arm] = model
        receipts[f"{source}/{seed}/{arm}"] = receipt["sha256"]
    return receipts


def render(people, curves, difficult, measured, interp):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(10,6.2), layout="constrained")
    keys = list(product(calibration.SOURCES, visual.parent.COLORS))
    for panel, (source,color) in zip(ax.ravel(), keys, strict=True):
        block = people[(people.source == source) & (people.color == color)]
        wide = block.pivot(index=["calibration","subject"],columns="arm",values="centered_nmse")
        for subject in block.subject.unique():
            val = wide.xs(subject,level="subject")
            base, = panel.plot(val.index,val.permuted_budget-val.ordered_budget,marker="o",label=subject)
            panel.plot(val.index,val.local-val.ordered_budget,linestyle="--",lw=1.1,color=base.get_color())
        panel.axhline(0,color=".3",lw=.8)
        panel.set(title=f"{source.replace('_',' ')} · {color}",xlabel="Shared gain (0) to per-color (1)",
                  ylabel="Reference minus ordered centered NMSE")
        panel.grid(alpha=.16)
    handles, labels = ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="outside lower center",frameon=False)
    fig.suptitle("Matched 640 coefficients, equal rate · solid reference permuted · dashed reference local\n"
                 "Separate vertical scales")
    fig.savefig(OUT/"people.png",dpi=210)
    plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(9.8,6), layout="constrained")
    t = np.arange(60)/10
    for panel,(source,color) in zip(ax.ravel(),keys,strict=True):
        c = visual.parent.COLORS.index(color)
        panel.plot(t,measured[:,c],color="black",lw=2,label="Measured")
        for arm,label,ink,style in (("local","Local 2 s","#bb5519","--"),
                                    ("ordered_budget","Ordered 6 s","#2853a5","-"),
                                    ("permuted_budget","Permuted 6 s","#1c8259",":"),
                                    ("whole_residual","Unrestricted 6 s","#8b4ba1","-.")):
            panel.plot(t,curves[source,interp,arm][:,c],c=ink,ls=style,label=label)
        for x in (2,4):
            panel.axvline(x,c=".8",lw=.8)
        panel.set(title=f"{source.replace('_',' ')} · {color}",xlabel="Seconds after picture onset",ylabel="Visual relative Hb")
    handles,labels = ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="outside lower center",frameon=False)
    fig.suptitle(f"Registered difficult clip · {difficult.subject} {difficult.part} {difficult.probe} {difficult.site}\n"
                 "Shared gain, first frozen seed, all models emit 12 bits")
    fig.savefig(OUT/"waveforms.png",dpi=210)
    plt.close(fig)


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    changes = cfg["calibrations"]
    if (cfg["experiment_id"] != "TK-OPEN-VISUAL-CODEC-BUDGET-v1" or cfg["visual_parent"] != calibration.CONFIG.name
            or cfg["source_parent"] != budget.CONFIG.name or visual.ROOT / cfg["output"] != OUT
            or changes != [0, .5, 1] or tuple(cfg["seeds"]) != visual.parent.SEEDS):
        raise ValueError("Visual codec-budget replay scope changed")
    start = time.monotonic()
    with owner_lock(OUT), threadpool_limits(limits=2):
        identity = {str(p.relative_to(visual.ROOT)): file_sha256(p) for p in
                    (CONFIG, Path(__file__), budget.OUT/"summary.json", calibration.OUT/"summary.json",
                     visual.OUT/"summary.json", visual.OUT/"clip_ledger.csv.gz", calibration.OUT/"seed_people.csv")}
        if (OUT/"resolved.json").is_file() and visual.json_read(OUT/"resolved.json") != identity:
            raise ValueError("Visual budget replay provenance changed")
        visual.json_write(OUT/"resolved.json",identity)
        if (OUT/"summary.json").is_file():
            return
        scale_summary = visual.json_read(calibration.OUT/"summary.json")
        budget_summary = visual.json_read(budget.OUT/"summary.json")
        visual_summary = visual.json_read(visual.OUT/"summary.json")
        for summary in (scale_summary,budget_summary,visual_summary):
            if summary["status"] != "completed":
                raise ValueError("incomplete Visual calibration or matched budget source")
        for dependency in (scale_summary["identity"],visual_summary["source"]):
            for path,digest in dependency.items():
                if file_sha256(visual.ROOT/path) != digest:
                    raise ValueError("Visual source identity changed")
        models,original_receipts,_ = visual.source_models()
        if original_receipts != visual_summary["receipts"]:
            raise ValueError("original MA/WG checkpoint identities changed")
        new_receipts = add_budget_models(models,budget_summary)
        meta, measured, _, census = visual.read_visual(visual.CleanPhysiologyCacheIndex(visual.MEASUREMENT),"validation")
        ledger = pd.read_csv(visual.OUT/"clip_ledger.csv.gz")
        keys = ["id","site","actual_start_sample"]
        pd.testing.assert_frame_equal(meta[keys],ledger.loc[ledger.split.eq("validation"),keys].reset_index(drop=True))
        clips = pd.read_csv(visual.OUT/"cases.csv")
        hard_clip = clips.loc[clips.case.eq("Difficult")].iloc[0]
        idx = int(hard_clip["index"])
        visual_sd = np.array(visual_summary["visual_training_sd"])
        metrics = ("wave_nmse","centered_nmse","slope_mse","signed_slope_error")
        result, curves = [], {}
        for field in scale_summary["mappings"]:
            source, interp = field["source"], field["calibration"]
            gain, offset = np.array(field["gain"]), np.array(field["offset"])
            adapted = measured*gain+offset
            for seed, arm in product(visual.parent.SEEDS,ARMS):
                model = models[source,seed][arm]
                pred = (model.decode(model.encode(adapted))["full"]-offset)/gain
                scores = visual.parent.score_shapes(measured,pred,visual_sd)
                scores["signed_slope_error"]=visual.slopes(pred-measured)
                for ci,color in enumerate(visual.parent.COLORS):
                    row={k:scores[k][:,ci] for k in metrics}
                    result.append(visual.aggregate(meta,row,[("source",source),("calibration",interp),("seed",seed),
                                                            ("arm",arm),("color",color)]))
                if seed==visual.parent.SEEDS[0]:
                    curves[source,interp,arm]=pred[idx]
        seeds=pd.concat(result,ignore_index=True)
        ref=pd.read_csv(calibration.OUT/"seed_people.csv")
        keys=["source","calibration","seed","subject","arm","color"]
        common=list(metrics[:3])
        a=seeds.loc[seeds.arm.isin(calibration.ARMS)].set_index(keys).sort_index()[common]
        b=ref.set_index(keys).sort_index()[common]
        pd.testing.assert_index_equal(a.index,b.index)
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
        people=seeds.groupby([k for k in keys if k!="seed"],as_index=False)[list(metrics)].mean()
        contrasts=[]
        for (source,interp,color),blk in people.groupby(["source","calibration","color"]):
            wide=blk.pivot(index="subject",columns="arm",values=list(metrics))
            for reference,metric in product(("local","permuted_budget","whole_residual"),metrics):
                base, candidate=wide[metric,reference],wide[metric,"ordered_budget"]
                if metric=="signed_slope_error":
                    base,candidate=base.abs(),candidate.abs()
                delta=base-candidate
                contrasts.append(dict(source=source,calibration=interp,color=color,metric=metric,reference=reference,
                                      ordered=candidate.mean(),baseline=base.mean(),gain=delta.mean(),
                                      positive_people=int((delta>0).sum()),people=len(delta)))
        table=pd.DataFrame(contrasts)
        people.to_csv(OUT/"people.csv",index=False)
        seeds.to_csv(OUT/"seed_people.csv",index=False)
        table.to_csv(OUT/"contrasts.csv",index=False)
        save_npz_atomic(OUT/"case.npz",measured=measured[idx],**{f"{s}_{c}_{arm}": x for (s,c,arm),x in curves.items()})
        render(people,curves,hard_clip,measured[idx],0)
        visual.json_write(OUT/"summary.json",dict(status="completed",experiment_id=cfg["experiment_id"],identity=identity,
                          census=census,original_model_sha256=original_receipts,budget_model_sha256=new_receipts,
                          matched_coefficients=640,emitted_bits=12,common_replay_max_abs=float(np.abs(a-b).max().max()),
                          primary=table.query("metric == 'centered_nmse'").to_dict("records"),elapsed_s=time.monotonic()-start))


if __name__=="__main__":
    run()
