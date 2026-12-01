"""Fit window-level cardiac-rate estimators against a separately qualified ECG target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import yaml

from run_dual_component_tokenizer import owner_lock
from src.foundation.cardiac_rate import BPM_GRID, CLARITY_INDEX, RateEvidence, consensus_rate, fit_rate_readout
from src.utils.io import file_sha256, save_npz_atomic

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"experiments/configs/physiology_semantic_tokenizer/open_mind_cardiac_rate_v1.yaml"
GROUP=["subject","run","half"]


def person_score(meta, rows, values):
    by_window=meta.iloc[rows][GROUP].assign(value=np.asarray(values))
    by_half=by_window.groupby(GROUP).value.mean()
    return by_half.groupby(level=["subject","run"]).mean().groupby(level="subject").mean()


def weights(meta, rows):
    m=meta.iloc[rows]
    per_half=m.groupby(GROUP).window_index.transform("size").to_numpy()
    per_run=m.groupby(["subject","run"]).half.transform("nunique").to_numpy()
    runs=m.groupby("subject").run.transform("nunique").to_numpy()
    return 1/(m.subject.nunique()*runs*per_run*per_half)


def donors(meta, available):
    """Allocate sources before looking at reference validity, frequency, or quality values."""
    result=np.full(len(meta),-1)
    for subset in meta.loc[available].groupby(GROUP).groups.values():
        ix=np.asarray(subset,dtype=int)
        ix=ix[np.argsort(meta.window_index.to_numpy()[ix],kind="stable")]
        if len(ix)<2: continue
        chosen=np.roll(ix,len(ix)//2)
        separation=np.abs(meta.window_index.to_numpy()[chosen]-meta.window_index.to_numpy()[ix])
        valid=separation>=2
        result[ix[valid]]=chosen[valid]
    return result


def weighted_quantile(values, w, q):
    ix=np.argsort(values,kind="stable")
    return float(np.asarray(values)[ix][np.searchsorted(np.cumsum(w[ix])/w.sum(),q)])


def evidence_fields(data):
    np.testing.assert_array_equal(data["bpm_grid"],BPM_GRID)
    result={}
    for name in ("eeg","optical","eeg_car"):
        result[name]=[RateEvidence(s,q,bool(ok)) for s,q,ok in zip(
            data[name+"_scores"],data[name+"_quality"],data[name+"_available"],strict=True)]
    return result


def views(evidence, arm, rows, donor):
    def select(name, index):
        return [evidence[name][i] if evidence[name][i].available else None for i in index]
    e=select("eeg_car" if arm in ("eeg_common_removed","fusion_common_removed") else "eeg",
             donor[rows] if arm=="donor_eeg_fit" else rows)
    o=select("optical",donor[rows] if arm=="donor_optical_fit" else rows)
    if arm in ("eeg","eeg_common_removed"):o=[None]*len(rows)
    if arm=="optical":e=[None]*len(rows)
    return e,o


def train_model(arm,reg,evidence,meta,train,donor,target):
    e,o=views(evidence,arm,train,donor)
    w=weights(meta,train)
    y=target[train]
    if arm=="dropout":
        e,o=e+e+[None]*len(e),o+[None]*len(o)+o
        w=np.tile(w/3,3)
        y=np.tile(y,3)
    return fit_rate_readout(e,o,y,weights=w,ridge=reg,waveforms=arm!="quality_only")


def fit_arm(arm,reg_grid,evidence,meta,tr,held,donor,target,runtime):
    folds=GroupKFold(3).split(tr,groups=meta.subject.iloc[tr])
    candidates={reg:[] for reg in reg_grid}
    for aa,bb in folds:
        fit,val=tr[aa],tr[bb]
        inputs=views(evidence,arm,val,donor)
        for reg in reg_grid:
            model=train_model(arm,reg,evidence,meta,fit,donor,target)
            pred=model.predict(*inputs)
            candidates[reg].extend(person_score(meta,val,np.abs(pred-target[val])))
    risk={k:float(np.mean(v)) for k,v in candidates.items()}
    reg=min(reg_grid,key=lambda key:(risk[key],-key))
    model=train_model(arm,reg,evidence,meta,tr,donor,target)
    inputs=views(evidence,arm,held,donor)
    predictions={arm:model.predict(*inputs)}
    if arm=="fusion":
        for source in ("eeg","optical"):
            x=views(evidence,"donor_"+source+"_fit",held,donor)
            predictions["fixed_donor_"+source]=model.predict(*x)
    if arm=="dropout":
        for name,view in (("eeg",([None]*len(held),inputs[1])),("optical",(inputs[0],[None]*len(held)))):
            predictions["synthetic_missing_"+name]=model.predict(*view)
    save_npz_atomic(runtime/f"{arm}_local.npz",coefficients=model.coefficients,waveforms=np.asarray(model.waveforms))
    return predictions,dict(arm=arm,selected_ridge=reg,inner_mae_bpm={str(k):v for k,v in risk.items()}),model


def study(meta,evidence,cfg,out,workers):
    target=meta.target_bpm.to_numpy(float)
    valid=meta.ecg_valid.to_numpy(bool) & np.isfinite(target)
    available={name:np.array([r.available for r in evidence[name]]) for name in ("eeg","optical","eeg_car")}
    common=available["eeg"] & available["optical"]
    source=donors(meta,common)
    good=valid & common & (source>=0)
    tr=np.flatnonzero(good & meta.split.eq("train") & (target>=BPM_GRID[0]) & (target<=BPM_GRID[-1]))
    held=np.flatnonzero(good & meta.split.eq("validation"))
    if set(meta.subject.iloc[tr]) & set(meta.subject.iloc[held]):
        raise ValueError("held person in fit")
    minimum=cfg["training"]["minimum_scorable_participants"]
    counts={}
    for split in ("train","validation"):
        keep=meta.split.eq(split).to_numpy()
        r=tr if split=="train" else held
        counts[split]=dict(planned_windows=int(keep.sum()),ecg_qualified=int((keep&valid).sum()),
                           predictor_pair_available=int((keep&common).sum()),windows_scored=len(r),
                           eligible_people=int(meta.subject.iloc[r].nunique()),
                           scored_outside_grid=int(((target[r]<BPM_GRID[0])|(target[r]>BPM_GRID[-1])).sum()))
    if any(counts[k]["eligible_people"]<minimum[k] for k in minimum):
        return dict(status="insufficient_reference_or_paired_support",support=counts,formal_models_fitted=0)
    runtime=out/"readouts_local"
    runtime.mkdir(exist_ok=True)
    w=weights(meta,tr)
    population=weighted_quantile(target[tr],w,.5)
    vals={"training_median":np.full(len(held),population)}
    e,o=views(evidence,"fusion",held,source)
    for key,data in (("physical_eeg",(e,[None]*len(e))),("physical_optical",([None]*len(o),o)),("physical_fusion",(e,o))):
        vals[key]=np.array([consensus_rate(a,b) for a,b in zip(*data,strict=True)])
    # Temporal position is available only to this specific negative control.
    position=meta.window_index.to_numpy(float)
    design=np.stack((np.ones(len(meta)),meta.half.to_numpy(float),position,position**2),axis=1)
    beta=np.linalg.lstsq(design[tr]*np.sqrt(w[:,None]),target[tr]*np.sqrt(w),rcond=None)[0]
    vals["time_only"]=design[held]@beta
    save_npz_atomic(runtime/"time_and_median.npz",time_beta=beta,training_median=np.array(population))
    selection=[]
    models={}
    with ThreadPoolExecutor(workers) as pool:
        tasks=[pool.submit(fit_arm,arm,cfg["training"]["regularization"],evidence,meta,tr,held,source,target,runtime)
               for arm in cfg["training"]["arms"]]
        for task in tasks:
            pred,choice,model=task.result()
            vals.update(pred)
            selection.append(choice)
            models[choice["arm"]]=model
    scores=[]
    q={}
    for name in ("eeg","optical"):
        values=np.array([r.quality[CLARITY_INDEX] for r in evidence[name]])
        q[name]=weighted_quantile(values[tr],w,.25)
    elo=np.array([r.quality[CLARITY_INDEX]<q["eeg"] for r in e])
    olo=np.array([r.quality[CLARITY_INDEX]<q["optical"] for r in o])
    strata={"all":np.ones(len(held),bool),"both_high":~elo&~olo,"eeg_low":elo&~olo,
            "optical_low":~elo&olo,"both_low":elo&olo}
    loss_table=[]
    for name,pred in vals.items():
        if not np.isfinite(pred).all():
            raise ValueError(f"nonfinite prediction in common-support arm {name}")
        loss_table.append(meta.iloc[held][GROUP+["window_index"]].assign(target_bpm=target[held],prediction=pred,method=name))
        for key,mask in strata.items():
            if not mask.any(): continue
            err=pred[mask]-target[held[mask]]
            mae=person_score(meta,held[mask],np.abs(err))
            mse=person_score(meta,held[mask],err**2)
            bias=person_score(meta,held[mask],err)
            for subj in mae.index:
                scores.append(dict(method=name,stratum=key,subject=subj,mae=mae[subj],rmse=np.sqrt(mse[subj]),
                    bias=bias[subj],centered_rmse=np.sqrt(max(0,mse[subj]-bias[subj]**2))))
    table=pd.DataFrame(scores)
    table.to_csv(out/"people_local.csv",index=False)
    pd.concat(loss_table,ignore_index=True).to_csv(out/"predictions_local.csv",index=False)
    meta.assign(donor_row=source,scored_primary=good).to_csv(out/"support_local.csv",index=False)
    missing={}
    for key,mask in (("eeg_only",available["eeg"]&~available["optical"]),("optical_only",~available["eeg"]&available["optical"]),
                     ("both_missing",~available["eeg"]&~available["optical"])):
        ix=np.flatnonzero(meta.split.eq("validation")&valid&mask)
        missing[key]=dict(windows=len(ix),people=int(meta.subject.iloc[ix].nunique()))
        if len(ix) and key!="both_missing":
            xx=views(evidence,"dropout",ix,source)
            alone="eeg" if key=="eeg_only" else "optical"
            for tag,model in (("dropout",models["dropout"]),(alone,models[alone])):
                est=model.predict(*xx)
                missing[key][tag+"_mae"]=person_score(meta,ix,np.abs(est-target[ix])).mean()
    complete=table.query("stratum=='all'").pivot(index="subject",columns="method",values="mae")
    rng=np.random.default_rng(61206)
    effects=[]
    for ref in complete.columns.difference(["fusion"]):
        diff=(complete[ref]-complete.fusion).to_numpy()
        samples=rng.integers(len(diff),size=(4000,len(diff)))
        low,high=np.quantile(diff[samples].mean(1),(.025,.975))
        effects.append(dict(reference=ref,people=len(diff),favorable=int((diff>0).sum()),gain_bpm=float(diff.mean()),paired_95=[low,high]))
    both_ref=np.isfinite(target[source[held]]) & valid[source[held]]
    h=held[both_ref]
    line=60*abs(50-47.619)
    return dict(status="completed",support=counts,formal_models_fitted=len(selection)*(3*len(cfg["training"]["regularization"])+1),
        selection=selection,clarity_thresholds=q,quality_support={k:dict(windows=int(mask.sum()),people=int(meta.subject.iloc[held[mask]].nunique()))
        for k,mask in strata.items()},natural_missing=missing,
        optical_alias_diagnostic=dict(candidate_bpm=line,tolerance_bpm=2,
            held_reference_fraction=float(np.mean(np.abs(target[held]-line)<=2)),
            predicted_fraction={k:float(np.mean(np.abs(v-line)<=2)) for k,v in vals.items()}),
        donor_gap_s_median=float(np.median(np.abs(position[held]-position[source[held]]))*30),
        donor_ecg_bpm_difference_when_scorable=(float(person_score(meta,h,np.abs(target[h]-target[source[h]])).mean()) if len(h) else None),
        metrics=table.groupby(["method","stratum"])[["mae","rmse","bias","centered_rmse"]].mean().reset_index().to_dict("records"),
        paired_mae=effects)


def main(workers):
    cfg=yaml.safe_load(CONFIG.read_text())
    out=ROOT/cfg["output"]
    if not 1<=workers<=len(cfg["training"]["arms"]):
        raise ValueError("fit workers outside number of independent arms")
    with owner_lock(out,"model_fit"):
        if (out/"summary.json").exists():
            raise FileExistsError("terminal cardiac evaluation already exists")
        receipt=out/"prepared_receipt.json"
        prep=out/"prepared.npz"
        meta=pd.read_csv(out/"windows_local.csv")
        rec=json.loads(receipt.read_text())
        if (rec.get("status")!="completed"
            or rec.get("files",{}).get(prep.name)!=file_sha256(prep)
            or rec["files"].get("windows_local.csv")!=file_sha256(out/"windows_local.csv")):
            raise ValueError("cardiac preparation receipt differs from scoring inputs")
        np.testing.assert_array_equal(meta.feature_row,np.arange(len(meta)))
        with np.load(prep,allow_pickle=False) as data:
            evidence=evidence_fields(data)
        for name,values in evidence.items():
            np.testing.assert_array_equal(meta[name+"_available"],[v.available for v in values])
        payload=study(meta,evidence,cfg,out,workers)
        payload.update(experiment_id=cfg["experiment_id"],contract_sha256=file_sha256(CONFIG),prepared_sha256=file_sha256(receipt),
                       score_reference="Independent ECG, bpm over a common native window")
        temp=out/"summary.pending"
        temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
        temp.replace(out/"summary.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1)
    main(parser.parse_args().workers)
