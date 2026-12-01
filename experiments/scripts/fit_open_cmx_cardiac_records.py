"""Estimate one typical heart rate per named CMx task acquisition, without cross-device window alignment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import yaml

from run_dual_component_tokenizer import owner_lock
from src.foundation.cardiac_rate import BPM_GRID, RateEvidence, consensus_rate, fit_rate_readout
from src.utils.io import file_sha256, save_npz_atomic

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"experiments/configs/physiology_semantic_tokenizer/open_cmx_record_cardiac_v1.yaml"
TASKS=("mentalarithmetic","nbackarithmetic")


def weight(meta,rows):
    m=meta.iloc[rows]
    per_visit=m.groupby(["subject","session"]).task.transform("size").to_numpy()
    nvisit=m.groupby("subject").session.transform("nunique").to_numpy()
    return 1/(m.subject.nunique()*nvisit*per_visit)


def person(meta,rows,x):
    m=meta.iloc[rows][["subject","session"]].assign(x=np.asarray(x))
    return m.groupby(["subject","session"]).x.mean().groupby("subject").mean()


def median(x,w):
    idx=np.argsort(x,kind="stable")
    return float(x[idx[np.searchsorted(np.cumsum(w[idx])/w.sum(),.5)]])


def make_donors(meta,admitted):
    """One person map for both tasks within a visit. No reference QC or rate enters this mapping."""
    donor=np.full(len(meta),-1,dtype=int)
    other_task=np.full(len(meta),-1,dtype=int)
    for _,group in meta.loc[admitted].groupby(["split","session"]):
        eligible=group.groupby("subject").task.agg(set).map(set(TASKS).__eq__)
        ids=sorted(eligible.index[eligible])
        if len(ids)<2: continue
        shifted=np.roll(ids,len(ids)//2)
        index={(r.subject,r.task):r.Index for r in group.itertuples()}
        for member,partner in zip(ids,shifted,strict=True):
            for t,task in enumerate(TASKS):
                row=index[member,task]
                donor[row]=index[partner,task]
                other_task[row]=index[member,TASKS[1-t]]
    return donor,other_task


def features(pack,support):
    result={}
    for m in ("eeg","optical","eeg_car"):
        key=f"{support}_{m}_"
        result[m]=[RateEvidence(s,q) if a else None for s,q,a in zip(pack[key+"scores"],pack[key+"quality"],
                                                                    pack[key+"available"],strict=True)]
        result[m+"_physical"]=pack[key+"physical_bpm"]
    return result


def inputs(features_,arm,rows,donor):
    ekey="eeg_car" if arm in ("eeg_common_removed","fusion_common_removed") else "eeg"
    e=[features_[ekey][i] for i in (donor[rows] if arm=="donor_eeg_fit" else rows)]
    o=[features_["optical"][i] for i in (donor[rows] if arm=="donor_optical_fit" else rows)]
    if arm=="optical": e=[None]*len(rows)
    if arm in ("eeg","eeg_common_removed"): o=[None]*len(rows)
    return e,o


def fit_model(arm,h,fields,meta,rows,donor,y):
    e,o=inputs(fields,arm,rows,donor)
    w=weight(meta,rows)
    target=y[rows]
    if arm=="dropout":
        e,o=e+e+[None]*len(e),o+[None]*len(o)+o
        target=np.tile(target,3)
        w=np.tile(w/3,3)
    return fit_rate_readout(e,o,target,weights=w.tolist(),ridge=h,waveforms=arm!="quality_only")


def valid_folds(meta,tr,common,nfold):
    grouped=meta.subject.iloc[tr]
    out=[]
    for a,b in GroupKFold(nfold).split(tr,groups=grouped):
        sub,val=tr[a],tr[b]
        train_ids=set(meta.subject.iloc[sub])
        valid_ids=set(meta.subject.iloc[val])
        if train_ids & valid_ids: raise ValueError("internal cardiac participant overlap")
        d,_=make_donors(meta,common & meta.subject.isin(train_ids).to_numpy())
        v,_=make_donors(meta,common & meta.subject.isin(valid_ids).to_numpy())
        sub=sub[d[sub]>=0]
        val=val[v[val]>=0]
        if not len(sub) or not len(val): return []
        out.append((sub,val,d,v))
    return out


def per_arm(arm,cfg,meta,fields,tr,val,y,donor,alt,folds,out,support):
    risks={v:[] for v in cfg["training"]["ridge"]}
    for sub,inner,ds,di in folds:
        e,o=inputs(fields,arm,inner,di)
        for pen in risks:
            model=fit_model(arm,pen,fields,meta,sub,ds,y)
            risks[pen].extend(person(meta,inner,np.abs(model.predict(e,o)-y[inner])))
    candidate={k:float(np.mean(v)) for k,v in risks.items()}
    chosen=min(candidate,key=lambda k:(candidate[k],-k))
    model=fit_model(arm,chosen,fields,meta,tr,donor,y)
    e,o=inputs(fields,arm,val,donor)
    pred={arm:model.predict(e,o)}
    if arm=="fusion":
        for name,src in (("other_person",donor),("other_task",alt)):
            for mod in ("eeg","optical"):
                a,b=inputs(fields,"donor_"+mod+"_fit",val,src)
                pred[f"replay_{name}_{mod}"]=model.predict(a,b)
    if arm=="dropout":
        pred["synthetic_eeg_missing"]=model.predict([None]*len(val),o)
        pred["synthetic_optical_missing"]=model.predict(e,[None]*len(val))
    save_npz_atomic(out/f"{support}_{arm}_local.npz",coefficients=model.coefficients,waveforms=np.array(model.waveforms))
    return model,pred,dict(arm=arm,ridge=chosen,cv_mae_bpm={str(k):v for k,v in candidate.items()})


def physical(fields,rows,donor):
    e,o=inputs(fields,"fusion",rows,donor)
    values={"physical_window_eeg":fields["eeg_physical"][rows],"physical_window_optical":fields["optical_physical"][rows]}
    for arm,port in (("eeg",(e,[None]*len(e))),("optical",([None]*len(o),o)),("fusion",(e,o))):
        values["physical_pooled_"+arm]=np.array([consensus_rate(a,b) for a,b in zip(*port,strict=True)])
    return values


def summarize(meta,rows,y,pred):
    scores=[]
    differences=[]
    local=[]
    for name,value in pred.items():
        if not np.isfinite(value).all(): raise ValueError(f"incomplete record prediction in {name}")
        delta=value-y[rows]
        mae=person(meta,rows,np.abs(delta))
        rmse=np.sqrt(person(meta,rows,delta**2))
        bias=person(meta,rows,delta)
        m=meta.iloc[rows][["subject","session","task"]].assign(measured=y[rows],estimated=value,method=name)
        local.append(m)
        paired=m.pivot(index=["subject","session"],columns="task",values=["measured","estimated"])
        paired=paired.reindex(columns=pd.MultiIndex.from_product((["measured","estimated"],TASKS))).dropna()
        change=paired[("measured",TASKS[1])]-paired[("measured",TASKS[0])]
        est_change=paired[("estimated",TASKS[1])]-paired[("estimated",TASKS[0])]
        if len(paired):
            rows_change=pd.DataFrame(dict(measured_change_bpm=change,estimated_change_bpm=est_change,
                mae_change_bpm=(change-est_change).abs())).groupby("subject").mean().reset_index()
            differences.append(rows_change.assign(method=name))
        scores.extend(dict(method=name,subject=k,mae_bpm=mae[k],rmse_bpm=rmse[k],bias_bpm=bias[k]) for k in mae.index)
    return pd.DataFrame(scores),pd.concat(differences,ignore_index=True) if differences else pd.DataFrame(),pd.concat(local,ignore_index=True)


def effects(wide,candidate):
    rng=np.random.default_rng(61206)
    result=[]
    for ref in wide.columns.difference([candidate]):
        v=(wide[ref]-wide[candidate]).dropna().to_numpy()
        draws=rng.integers(len(v),size=(4000,len(v)))
        lo,hi=np.quantile(v[draws].mean(1),(.025,.975))
        result.append(dict(reference=ref,people=len(v),gain_bpm=float(v.mean()),favorable=int((v>0).sum()),ci95=[lo,hi]))
    return result


def analyze(meta,pack,cfg,support,out,workers):
    fields=features(pack,support)
    y=meta[f"{support}_target_bpm"].to_numpy(float)
    valid=meta[f"{support}_ecg_valid"].to_numpy(bool)&np.isfinite(y)
    common=np.array([a is not None and b is not None for a,b in zip(fields["eeg"],fields["optical"],strict=True)])
    donor,alt=make_donors(meta,common)
    fit=valid & common & (donor>=0) & meta.split.eq("train") & (y>=BPM_GRID[0]) & (y<=BPM_GRID[-1])
    test=valid & common & (donor>=0) & meta.split.eq("validation")
    tr,val=np.flatnonzero(fit),np.flatnonzero(test)
    counts={}
    for key,rows in (("train",tr),("validation",val)):
        g=meta.split.eq(key).to_numpy()
        counts[key]=dict(planned=int(g.sum()),qualified_ecg=int((g&valid).sum()),sensors_present=int((g&common).sum()),
            scored_records=len(rows),scored_people=int(meta.subject.iloc[rows].nunique()),
            reference_outside_grid=int((g&valid&((y<BPM_GRID[0])|(y>BPM_GRID[-1]))).sum()))
    if any(counts[k]["scored_people"]<v for k,v in cfg["training"]["minimum_people"].items()):
        return dict(status="insufficient_reference_or_sensor_support",counts=counts)
    nfold=3 if counts["train"]["scored_people"]>=6 else 2
    folds=valid_folds(meta,tr,common,nfold)
    if not folds: return dict(status="insufficient_internal_donor_support",counts=counts)
    preds=physical(fields,val,donor)
    global_y=median(y[tr],weight(meta,tr))
    preds["training_median"]=np.repeat(global_y,len(val))
    prior=np.empty(len(val))
    for task in TASKS:
        sel=tr[meta.task.to_numpy()[tr]==task]
        if not len(sel): return dict(status="insufficient_fitting_task_reference",counts=counts)
        prior[meta.task.to_numpy()[val]==task]=median(y[sel],weight(meta,sel))
    preds["task_median"]=prior
    selections=[]
    learned={}
    with ThreadPoolExecutor(workers) as pool:
        jobs=[pool.submit(per_arm,arm,cfg,meta,fields,tr,val,y,donor,alt,folds,out,support)
              for arm in cfg["training"]["arms"]]
        for job in jobs:
            model,pred,sel=job.result()
            selections.append(sel)
            learned[sel["arm"]]=model
            preds.update(pred)
    # Select a deployable strongest unimodal reference on training people, including non-trained estimators.
    chosen={}
    for mod in ("eeg","optical"):
        risk={name:[] for name in (f"physical_pooled_{mod}",f"physical_window_{mod}")}
        for _,v,_,dv in folds:
            pp=physical(fields,v,dv)
            for key in risk:
                risk[key].extend(person(meta,v,np.abs(pp[key]-y[v])))
        means={k:float(np.mean(x)) for k,x in risk.items()}
        sel=next(s for s in selections if s["arm"]==mod)
        means[mod]=min(sel["cv_mae_bpm"].values())
        best=min(means,key=means.get)
        chosen[mod]=dict(method=best,internal_mae_bpm=means)
        preds["selected_"+mod]=preds[best]
    scores,changes,local=summarize(meta,val,y,preds)
    scores.to_csv(out/f"{support}_people_local.csv",index=False)
    changes.to_csv(out/f"{support}_paired_task_changes_local.csv",index=False)
    local.to_csv(out/f"{support}_predictions_local.csv",index=False)
    meta.assign(scored_train=fit,scored_validation=test,donor_row=donor,other_task_row=alt).to_csv(out/f"{support}_support_local.csv",index=False)
    missing={}
    eok=np.array([x is not None for x in fields["eeg"]])
    ook=np.array([x is not None for x in fields["optical"]])
    for k,take in (("only_eeg",eok&~ook),("only_optical",~eok&ook),("both_absent",~eok&~ook)):
        rows=np.flatnonzero(valid&meta.split.eq("validation")&take)
        missing[k]=dict(records=len(rows),people=int(meta.subject.iloc[rows].nunique()))
        if len(rows) and k!="both_absent":
            x=inputs(fields,"dropout",rows,donor)
            missing[k]["dropout_mae_bpm"]=float(person(meta,rows,np.abs(learned["dropout"].predict(*x)-y[rows])).mean())
    output=dict(status="completed",counts=counts,inner_folds=nfold,model_fits=len(selections)*(nfold*len(cfg["training"]["ridge"])+1),
        selections=selections,selected_unimodal=chosen,natural_missing=missing,
        metrics=scores.groupby("method")[["mae_bpm","rmse_bpm","bias_bpm"]].mean().to_dict(orient="index"),
        contrasts=effects(scores.pivot(index="subject",columns="method",values="mae_bpm"),"fusion"))
    if not changes.empty:
        output["task_change"]=changes.groupby("method").mae_change_bpm.agg(["mean","count"]).to_dict(orient="index")
        output["task_change_contrasts"]=effects(changes.pivot(index="subject",columns="method",values="mae_change_bpm"),"fusion")
    if support=="full":
        fig,ax=plt.subplots(1,2,figsize=(8.8,3.7),layout="constrained")
        p=local[local.method.eq("fusion")]
        for task,marker,col in zip(TASKS,("o","s"),("#1f7d71","#b6684e"),strict=True):
            sub=p[p.task.eq(task)]
            ax[0].scatter(sub.measured,sub.estimated,marker=marker,color=col,label=task)
        lim=[min(p.measured.min(),p.estimated.min())-2,max(p.measured.max(),p.estimated.max())+2]
        ax[0].plot(lim,lim,"--",color=".4")
        ax[0].set(xlim=lim,ylim=lim,xlabel="Chest ECG task rate (bpm)",ylabel="Estimated task rate (bpm)")
        ax[0].legend(fontsize=7)
        show=("training_median","selected_eeg","selected_optical","fusion","donor_eeg_fit","donor_optical_fit")
        wide=scores.pivot(index="subject",columns="method",values="mae_bpm")
        for i,key in enumerate(show):
            ax[1].scatter(wide[key],np.full(len(wide),i),s=16,color="#346a86")
            ax[1].scatter(wide[key].mean(),i,marker="D",s=33,color="#ab4c42")
        ax[1].set(yticks=np.arange(len(show)),yticklabels=show,xlabel="Subject mean absolute error (bpm)")
        fig.savefig(out/"held_record_rates.png",dpi=240)
        plt.close(fig)
    return output


def run(workers):
    cfg=yaml.safe_load(CONFIG.read_text())
    out=ROOT/cfg["output"]
    if not 1<=workers<=len(cfg["training"]["arms"]): raise ValueError("invalid model worker count")
    with owner_lock(out,"readout"):
        if (out/"summary.json").exists(): raise FileExistsError("terminal CMx record analysis already exists")
        receipt=out/"prepared_receipt.json"
        r=json.loads(receipt.read_text())
        if r.get("status")!="completed":
            raise ValueError("CMx record preparation did not complete")
        for name in ("records_local.csv","prepared.npz"):
            if r["files"].get(name)!=file_sha256(out/name):raise ValueError("CMx cardiac inputs differ from receipt")
        meta=pd.read_csv(out/"records_local.csv")
        np.testing.assert_array_equal(meta.record_row,np.arange(len(meta)))
        context=yaml.safe_load(CONFIG.with_name(cfg["context_contract"]).read_text())["scope"]
        expected={(f"sub-{p:03d}",v,t,split) for split,cohort in context["cohorts"].items()
                  for p,v,t in product(cohort["people"],cohort["sessions"],context["tasks"])}
        actual=set(meta[["subject","session","task","split"]].itertuples(index=False,name=None))
        if len(meta)!=52 or actual!=expected:
            raise ValueError("CMx planned record set changed")
        if set(meta.subject[meta.split.eq("train")]) & set(meta.subject[meta.split.eq("validation")]):
            raise ValueError("CMx fitting person overlaps an evaluated participant")
        identity=dict(contract=file_sha256(CONFIG),prepared=file_sha256(receipt),runner=file_sha256(Path(__file__)))
        old=out/"readout_status.json"
        if old.exists() and json.loads(old.read_text())["identity"]!=identity:
            raise ValueError("an earlier record-level fit used different inputs or software")
        def write(path,value):
            temp=path.with_suffix(".pending")
            temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
            temp.replace(path)
        write(old,dict(status="running",identity=identity,workers=workers))
        results={}
        try:
            with np.load(out/"prepared.npz",allow_pickle=False) as data:
                np.testing.assert_array_equal(data["bpm_grid"],BPM_GRID)
                for support in ("full","central"):
                    partial=out/(support+"_result.json")
                    if partial.exists():
                        prior=json.loads(partial.read_text())
                        if prior["identity"]!=identity: raise ValueError("partial fit identity changed")
                        results[support]=prior["result"]
                    else:
                        results[support]=analyze(meta,data,cfg,support,out,workers)
                        write(partial,dict(identity=identity,result=results[support]))
        except BaseException as error:
            failure=dict(status="failed",identity=identity,error=f"{type(error).__name__}: {error}")
            write(out/f"readout_failure_{time.time_ns()}.json",failure)
            write(old,failure)
            raise
        result=dict(status=results["full"]["status"],experiment_id=cfg["experiment_id"],measurement="record-level typical rate in bpm",
                    contract_sha256=file_sha256(CONFIG),preparation_sha256=file_sha256(receipt),supports=results)
        write(out/"summary.json",result)
        write(old,dict(status=result["status"],identity=identity))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1)
    run(parser.parse_args().workers)
