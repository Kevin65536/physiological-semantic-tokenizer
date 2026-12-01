"""Predict a later four-bit optical family from a four-bit shape in the preceding observed window."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

import numpy as np
import pandas as pd
import yaml

import train_open_mind_direction as parent
from run_dual_component_tokenizer import owner_lock
from src.foundation.hb_binned_shapes import fit_shape_book, normalize_book, unit_shapes
from src.foundation.hb_trajectory_codec import nearest
from src.utils.io import file_sha256, save_npz_atomic

CONFIG=parent.VENDOR_CONFIG.with_name("open_mind_shape_transition_v1.yaml")
BASE=parent.ROOT/"experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind"
OUT=BASE/"shape_transition_v1"


def labels_of(waves, book):
    return nearest(waves.reshape(-1,12), book.reshape(16,12)).reshape(waves.shape[:2])


def geometric_book():
    t=np.arange(6)-2.5
    templates=np.stack((t,-t,t*t,-t*t))
    return normalize_book(np.stack([np.column_stack(pair) for pair in product(templates,repeat=2)]))


def counts(source, target, conditions, weights):
    n,sites=source.shape
    result=np.zeros((4,sites,16,16))
    np.add.at(result,(np.broadcast_to(conditions[:,None],source.shape),np.broadcast_to(np.arange(sites),source.shape),
                      source,target),np.broadcast_to(weights[:,None],(n,sites)))
    return result


def predict(table, condition, source, prior_mass, strength):
    marginal=table.sum(axis=2)
    prior=(marginal+prior_mass/16)/(marginal.sum(-1,keepdims=True)+prior_mass)
    cells=table[condition[:,None],np.arange(source.shape[1]),source]
    base=prior[condition]
    return base if strength=="prior" else (cells+strength*base)/(cells.sum(-1,keepdims=True)+strength)


def scores(pred, target):
    realized=np.take_along_axis(pred,target[...,None],axis=-1)[...,0]
    return (1-2*realized+np.square(pred).sum(-1)).mean(1)


def fit_seed(seed, early, late, meta, cfg, folds, fit, held, shape_root):
    geom=labels_of(early,geometric_book())
    condition=meta.value.to_numpy(dtype=int)-4
    donor=meta.donor.to_numpy()
    if not np.array_equal(condition[donor],condition):
        raise ValueError("transition donor is from another direction")
    fitting=[]
    for tr,val in folds:
        w=np.repeat(parent.participant_weights(meta,tr)/8,8)
        book=fit_shape_book(late[tr].reshape(-1,6,2),w,16,seed)
        # Only fitting and inner-evaluation participants are used at selection time.
        sources=np.zeros((len(meta),8),dtype=np.uint8)
        targets=np.zeros_like(sources)
        sources[fit]=labels_of(early[fit],book)
        targets[fit]=labels_of(late[fit],book)
        fitting.append((tr,val,sources,targets))
    with np.load(shape_root/f"books_{seed}_local.npz",allow_pickle=False) as saved:
        final_book=saved["fitted_mind_joint"]
    future=labels_of(late,final_book)
    past=labels_of(early,final_book)
    with np.load(shape_root/f"held_codes_{seed}_local.npz") as stored:
        codes=stored["fitted_mind_joint"]
        np.testing.assert_array_equal(future[held].ravel(),np.column_stack((codes>>4,codes&15)).ravel())
    methods=("prior","paired","donor_fit","geometric")
    rows,settings=[],[]
    output,parameters={},{}
    for side,cols in (("C3",slice(0,4)),("C4",slice(4,8))):
        predictions={}
        for method in methods:
            options=list(product(cfg["prior_pseudocount"],(["prior"] if method=="prior" else cfg["transition_pseudocount"])))
            risks={k:[] for k in options}
            for tr,val,x,y in fitting:
                source=geom if method=="geometric" else (x[donor] if method=="donor_fit" else x)
                weights=parent.participant_weights(meta,tr)*len(tr)
                tab=counts(source[tr,cols],y[tr,cols],condition[tr],weights)
                # Each full acquisition half contains the same number of opportunities per
                # direction, so event means within each person match the registered hierarchy.
                balance=parent.participant_weights(meta,val)
                ids=meta.subject.iloc[val].to_numpy()
                group=np.unique(ids,return_inverse=True)[1]
                denom=np.bincount(group,weights=balance)
                for key in options:
                    q=predict(tab,condition[val],source[val,cols],*key)
                    loss=scores(q,y[val,cols])
                    risks[key].extend(np.bincount(group,weights=loss*balance)/denom)
            def rank(k):
                # Equal risks favor the simpler, more strongly smoothed transition.
                return (np.mean(risks[k]),-(np.inf if k[1]=="prior" else k[1]),-k[0])
            selected=min(options,key=rank)
            source=geom if method=="geometric" else (past[donor] if method=="donor_fit" else past)
            weights=parent.participant_weights(meta,fit)*len(fit)
            tab=counts(source[fit,cols],future[fit,cols],condition[fit],weights)
            parameters[f"{side}_{method}"]=tab
            predictions[method]=predict(tab,condition[held],source[held,cols],*selected)
            if method=="paired":
                predictions["paired_donor_replay"]=predict(tab,condition[held],past[donor[held],cols],*selected)
            settings.append(dict(seed=seed,method=method,side=side,prior_mass=selected[0],transition_mass=selected[1],
                                 internal_brier=float(np.mean(risks[selected]))))
        predictions["uniform"]=np.full_like(predictions["paired"],1/16)
        output[f"{side}_truth"]=future[held,cols]
        for method,q in predictions.items():
            np.testing.assert_allclose(q.sum(-1),1,atol=1e-12)
            output[f"{side}_{method}"]=q
            loss=scores(q,future[held,cols])
            ba=parent.by_person(loss,meta,held)
            rows.extend(dict(seed=seed,side=side,method=method,subject=k,brier=ba[k]) for k in ba.index)
    save_npz_atomic(OUT/f"counts_{seed}_local.npz",**parameters)
    save_npz_atomic(OUT/f"predictions_{seed}_local.npz",held=held,**output)
    return rows,settings


def run():
    cfg=yaml.safe_load(CONFIG.read_text())
    shape_root=BASE/"shape_transfer_v1"
    if file_sha256(shape_root/"summary.json")!=cfg["parent_sha256"]:
        raise ValueError("verified MIND shape codebook parent changed")
    with owner_lock(OUT):
        if (OUT/"summary.json").exists():
            raise FileExistsError("terminal shape transition study exists")
        p=BASE/"direction_vendor_v5_1"
        meta=pd.read_csv(p/"mechanism_events_local.csv")
        src=p/"prepared_inputs_local.npz"
        if file_sha256(src)!=json.loads((p/"prepared_receipt.json").read_text())["files"][src.name]:
            raise ValueError("parent inputs changed")
        fields=[]
        with np.load(src,allow_pickle=False) as a:
            for key in ("history","target"):
                y=a[key][meta.source_trial_row,-6:].transpose(0,2,1,3)
                shapes,valid=unit_shapes(y.reshape(-1,6,2))
                if not valid.all():
                    raise ValueError("nonconstant early and late measured shapes required")
                fields.append(shapes.reshape(y.shape))
        folds,fit,held=parent.partition(meta,parent.read_config(parent.VENDOR_CONFIG))
        seeds=json.loads((shape_root/"summary.json").read_text())["seeds"]
        rows,select=[],[]
        with ThreadPoolExecutor(3) as pool:
            tasks=[pool.submit(fit_seed,seed,*fields,meta,cfg,folds,fit,held,shape_root) for seed in seeds]
            for task in tasks:
                scores_,settings=task.result()
                rows.extend(scores_)
                select.extend(settings)
        table=pd.DataFrame(rows)
        table.to_csv(OUT/"people_local.csv",index=False)
        pscore=table.groupby(["side","method","subject"]).brier.mean()
        rng=np.random.default_rng(61205)
        contrasts=[]
        for side in parent.SIDES:
            wide=pscore.loc[side].unstack("method")
            for ref in wide.columns.difference(["paired"]):
                contrasts.append(dict(side=side,reference=ref,**parent.paired_interval(wide[ref]-wide.paired,4000,rng)))
        result=dict(status="completed",experiment_id=cfg["experiment_id"],contract_sha256=file_sha256(CONFIG),
                    parent_sha256=cfg["parent_sha256"],people=meta.groupby("split").subject.nunique().to_dict(),
                    events=meta.groupby("split").size().to_dict(),selection=select,paired=contrasts,
                    means=pscore.groupby(["side","method"]).mean().unstack().to_dict(orient="index"))
        parent.atomic(OUT/"summary.json",result)


if __name__=="__main__":
    run()
