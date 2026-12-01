"""Cross the frozen and revised cardiac observations and refit the identical record-level estimators."""
import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import yaml

import fit_open_cmx_cardiac_records as primary
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256

CONFIG=primary.CONFIG.with_name("open_cmx_cardiac_transient_v1.yaml")
SENSORS={
    "transient_eeg_only_change":("eeg","eeg_car",None),
    "harmonic_optical_only_change":(None,None,"optical"),
    "both_revised":("eeg","eeg_car","optical"),
    "channel_only_envelope":("eeg_channel","eeg_car","optical"),
    "independently_shifted_leads":("eeg_shifted","eeg_car","optical"),
}


def merge_features(old,new,support,specs):
    arrays={}
    fallbacks={}
    for dest,src in zip(("eeg","eeg_car","optical"),specs,strict=True):
        before=f"{support}_{dest}_"
        good=old[before+"available"].astype(bool)
        after=f"{support}_{src}_" if src is not None else None
        eligible=good & new[after+"available"].astype(bool) if after else np.zeros(len(good),bool)
        fallbacks[dest]=int((good&~eligible).sum()) if after else 0
        for name in ("available","scores","quality","physical_bpm"):
            value=old[before+name].copy()
            if after:
                value[eligible]=new[after+name][eligible]
            arrays[before+name]=value
        np.testing.assert_array_equal(arrays[before+"available"],good)
    return arrays,fallbacks


def compare(people,reference,candidate,reference_name,candidate_name):
    a=people[candidate].set_index(["method","subject"]).loc[candidate_name].mae_bpm
    b=people[reference].set_index(["method","subject"]).loc[reference_name].mae_bpm
    pd.testing.assert_index_equal(a.sort_index().index,b.sort_index().index)
    v=(b-a).sort_index().to_numpy()
    rng=np.random.default_rng(61206)
    ci=np.quantile(v[rng.integers(len(v),size=(4000,len(v)))].mean(1),(.025,.975))
    return dict(candidate=candidate,candidate_readout=candidate_name,reference=reference,reference_readout=reference_name,
                gain_bpm=float(v.mean()),people=len(v),favorable=int((v>0).sum()),ci95=ci.tolist())


def plot(results,path):
    show=[("original","fusion"),("transient_eeg_only_change","fusion"),("harmonic_optical_only_change","fusion"),
          ("both_revised","fusion"),("both_revised","eeg"),("both_revised","optical")]
    labels=["Original fusion","EEG change only","Optical change only","Revised fusion","Revised EEG","Revised optical"]
    figure,axes=plt.subplots(1,2,figsize=(8.7,3.6),sharey=True,layout="constrained")
    for panel,axis in zip(("full","central"),axes,strict=True):
        for i,(cond,arm) in enumerate(show):
            row=results[panel][cond]
            v=row.loc[row.method.eq(arm),"mae_bpm"].to_numpy()
            axis.scatter(v,np.full(len(v),i),s=18,color="#42779a")
            axis.scatter(v.mean(),i,s=38,marker="D",color="#9f473c")
        axis.set(title=panel.capitalize()+" record support",yticks=range(len(show)),yticklabels=labels,
                 xlabel="Mean absolute error per person (bpm)")
        axis.grid(axis="x",alpha=.2)
    figure.savefig(path,dpi=240)
    plt.close(figure)


def run(workers):
    cfg=yaml.safe_load(CONFIG.read_text())
    parent_cfg=yaml.safe_load(primary.CONFIG.read_text())
    old_dir=primary.ROOT/parent_cfg["output"]
    out=primary.ROOT/cfg["output"]
    traces=out/"prepared_transient.npz"
    if set(SENSORS)!=set(cfg["conditions"]):raise ValueError("changed set of feature interventions")
    paths={old_dir/"records_local.csv":cfg["parent_records_sha256"],old_dir/"prepared.npz":cfg["parent_arrays_sha256"],
           old_dir/"summary.json":cfg["parent_result_sha256"],old_dir/"prepared_receipt.json":cfg["parent_preparation_sha256"]}
    if any(file_sha256(p)!=sha for p,sha in paths.items()):raise ValueError("parent records changed after selection of this diagnostic")
    if not 1<=workers<=len(parent_cfg["training"]["arms"]):raise ValueError("invalid model worker count")
    receipt=out/"prepared_receipt.json"
    rec=json.loads(receipt.read_text())
    if rec["files"]["prepared_transient.npz"]!=file_sha256(traces):raise ValueError("transient feature receipt differs from computed arrays")
    identity=dict(contract=file_sha256(CONFIG),preparation=file_sha256(receipt),estimation=file_sha256(Path(primary.__file__)),
                  experiment=file_sha256(Path(__file__)),parent=cfg["parent_result_sha256"])
    def write(p,data):
        tmp=p.with_suffix(".pending")
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
        tmp.replace(p)
    meta=pd.read_csv(old_dir/"records_local.csv")
    snapshot=json.loads((old_dir/"summary.json").read_text())["supports"]
    with owner_lock(out,"readout"):
        if (out/"summary.json").exists():raise FileExistsError("terminal transient study exists")
        ledger=out/"model_status.json"
        if ledger.exists() and json.loads(ledger.read_text())["identity"]!=identity:
            raise ValueError("retained work uses another frozen model identity")
        write(ledger,dict(status="running",identity=identity))
        scores_by_support={}
        packed={}
        try:
            with np.load(old_dir/"prepared.npz",allow_pickle=False) as old,np.load(traces,allow_pickle=False) as new:
                np.testing.assert_array_equal(old["bpm_grid"],new["bpm_grid"])
                for support in ("full","central"):
                    people={"original":pd.read_csv(old_dir/f"{support}_people_local.csv")}
                    overview={"original":dict(metrics=snapshot[support]["metrics"],task_change=snapshot[support]["task_change"])}
                    reported_misses={}
                    frequencies={}
                    for cond in cfg["conditions"]:
                        sub=out/cond
                        sub.mkdir(exist_ok=True)
                        mixed,missed=merge_features(old,new,support,SENSORS[cond])
                        reported_misses[cond]=missed
                        saved=sub/(support+"_result.json")
                        if saved.exists():
                            point=json.loads(saved.read_text())
                            if point["identity"]!=identity:raise ValueError("earlier feature fit identity differs")
                            result=point["result"]
                        else:
                            result=primary.analyze(meta,mixed,parent_cfg,support,sub,workers)
                            write(saved,dict(identity=identity,result=result))
                        if result["counts"]!=snapshot[support]["counts"]: raise ValueError("same-scoring-support condition failed")
                        table=pd.read_csv(sub/f"{support}_people_local.csv")
                        people[cond]=table
                        pred=pd.read_csv(sub/f"{support}_predictions_local.csv")
                        frequencies[cond]={}
                        for name in ("eeg","optical","fusion","physical_window_eeg","physical_window_optical"):
                            a=pred.loc[pred.method.eq(name),"estimated"].to_numpy()
                            frequencies[cond][name]=float((np.abs(a[:,None]-np.array([48,72,96])).min(1)<=1).mean())
                        overview[cond]=dict(metrics=result["metrics"],task_change=result["task_change"],selected_unimodal=result["selected_unimodal"])
                    refs=[("original","fusion"),("original","optical"),("original","physical_window_optical"),
                          ("transient_eeg_only_change","fusion"),("harmonic_optical_only_change","fusion"),
                          ("both_revised","eeg"),("both_revised","optical"),("both_revised","selected_optical"),
                          ("both_revised","physical_window_optical"),("both_revised","donor_eeg_fit"),
                          ("both_revised","donor_optical_fit"),("both_revised","replay_other_person_eeg"),
                          ("channel_only_envelope","fusion"),("independently_shifted_leads","fusion")]
                    effects=[compare(people,c,"both_revised",arm,"fusion") for c,arm in refs]
                    effects.append(compare(people,"original","both_revised","eeg","eeg"))
                    packed[support]=dict(counts=snapshot[support]["counts"],feature_fallbacks=reported_misses,
                        models=overview,paired=effects,preselected_48_72_96_bpm_fraction=frequencies,
                        retrained_fits=len(SENSORS)*snapshot[support]["model_fits"])
                    scores_by_support[support]=people
            plot(scores_by_support,out/"transient_people.png")
            write(out/"summary.json",dict(status="completed",experiment_id=cfg["experiment_id"],
                    identity=identity,supports=packed,analysis="exploratory reuse after the original result"))
            write(ledger,dict(status="completed",identity=identity))
        except BaseException as error:
            failure=dict(status="failed",identity=identity,error=f"{type(error).__name__}: {error}")
            write(out/f"failure_{time.time_ns()}.json",failure)
            write(ledger,failure)
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=5)
    run(parser.parse_args().workers)
