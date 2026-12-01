"""Forecast the same learned Hb family that represents a visible future waveform."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import yaml

import train_open_mind_direction as parent
from run_dual_component_tokenizer import owner_lock
from src.foundation.hb_binned_shapes import fit_shape_book, unit_shapes
from src.foundation.hb_trajectory_codec import nearest
from src.utils.io import file_sha256, save_npz_atomic

CONFIG = parent.VENDOR_CONFIG.with_name("open_mind_shape_forecast_v1.yaml")
BASE = parent.ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/mind"
OUT = BASE/"shape_forecast_v1"


def simplex(scores):
    """Euclidean projection of arbitrary class scores onto the probability simplex."""
    sorted_values = np.sort(scores, axis=-1)[..., ::-1]
    threshold = (np.cumsum(sorted_values, axis=-1) - 1) / np.arange(1, scores.shape[-1]+1)
    last = (sorted_values > threshold).sum(-1, keepdims=True) - 1
    return np.maximum(scores - np.take_along_axis(threshold,last,axis=-1), 0)


def shape_ids(waves, book):
    return nearest(waves.reshape(-1,12), book.reshape(16,12)).reshape(waves.shape[:2])


def brier_accuracy(prob, ids):
    target = np.eye(16)[ids]
    np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-10)
    return ((prob-target)**2).sum(-1).mean(1), (prob.argmax(-1)==ids).mean(1)


def get_features(data, side, cfg):
    channels = np.arange(0 if side=="C3" else 1, 8, 2)
    bins = {}
    for field in ("eeg", "pre"):
        inp = data[field][:,:,channels]
        bins[field] = parent.spectral(inp,cfg["support"]["eeg_spectral_hz"]).reshape(len(inp),3,-1)
    return (bins["eeg"]-bins["pre"].mean(1,keepdims=True)).reshape(len(inp),-1)


def train_readout(history, source, ids, meta, fit, held, weight, penalty, alternate=None):
    hloc, hscale = parent.train_scale(history,fit)
    xloc, xscale = parent.train_scale(source,fit)
    h = (history-hloc)/hscale
    def design(rows, eeg):
        if weight == 0:
            return h[rows]
        return np.column_stack((h[rows], np.sqrt(weight)*(eeg[rows]-xloc)/xscale))
    y = np.eye(16)[ids[fit]].reshape(len(fit),-1)
    w = parent.participant_weights(meta,fit)*len(fit)
    model = Ridge(alpha=penalty*len(fit)).fit(design(fit,source), y, sample_weight=w)
    def predict(eeg):
        return simplex(model.predict(design(held,eeg)).reshape(len(held),ids.shape[1],16))
    output = predict(source)
    state = dict(hloc=hloc,hscale=hscale,xloc=xloc,xscale=xscale,weight=weight,penalty=penalty,
                 coefficients=model.coef_,intercept=model.intercept_)
    return output, predict(alternate) if alternate is not None else None, state


def codebooks(seed, shapes, meta, folds, fit, held, shape_root):
    n, sites = shapes.shape[:2]
    ids = []
    for tr, val in folds:
        weights = np.repeat(parent.participant_weights(meta,tr)/sites,sites)
        book = fit_shape_book(shapes[tr].reshape(-1,6,2), weights, 16, seed)
        classes = np.full((n,sites),255,dtype=np.uint8)
        classes[fit] = shape_ids(shapes[fit],book)
        ids.append(classes)
    with np.load(shape_root/f"books_{seed}_local.npz", allow_pickle=False) as data:
        final = shape_ids(shapes,data["fitted_mind_joint"])
    with np.load(shape_root/f"held_codes_{seed}_local.npz", allow_pickle=False) as data:
        packet = data["fitted_mind_joint"]
        stored = np.column_stack((packet>>4,packet&15)).ravel()
        np.testing.assert_array_equal(final[held].ravel(),stored[:len(held)*sites])
    return ids, final


def score_seed(seed, shapes, meta, data, spec, cfg, folds, fit, held, shape_root):
    internal, external = codebooks(seed,shapes,meta,folds,fit,held,shape_root)
    donor = meta.donor.to_numpy()
    cond = parent.condition_features(meta)
    history = np.column_stack((data["history"].reshape(len(meta),-1),cond))
    eeg = {side:get_features(data,side,cfg) for side in parent.SIDES}
    rows, selection, traces = [], [], []
    scores, fitted = {}, {}
    for si,side in enumerate(parent.SIDES):
        pick = slice(4*si,4*(si+1))
        future = external[:,pick]
        source = eeg[side]
        scores[f"{side}_truth"] = future[held]
        p = np.empty((len(held),4,16))
        for label in parent.DIRECTIONS:
            train_class = fit[meta.value.to_numpy()[fit]==label]
            weights = parent.participant_weights(meta,train_class)
            prior = np.average(np.eye(16)[future[train_class]],axis=0,weights=weights)
            p[meta.value.to_numpy()[held]==label]=prior
            fitted[f"{side}_prior_{label}"] = prior
        predictions = dict(direction_prior=p)
        for arm in spec["arms"]:
            hx = cond if arm=="eeg" else history
            sx = source[donor] if arm=="donor_fit" else (eeg[parent.SIDES[1-si]] if arm=="opposite" else source)
            block_weight = [0] if arm=="history" else ([1] if arm=="eeg" else spec["eeg_block_weights"])
            risks = {}
            for weight, pen in product(block_weight,spec["regularization"]):
                fold_risk = []
                for (train, val), labels in zip(folds,internal,strict=True):
                    v = labels[:,pick]
                    prob,_,_ = train_readout(hx,sx,v,meta,train,val,weight,pen)
                    loss,_ = brier_accuracy(prob,v[val])
                    fold_risk.extend(parent.by_person(loss,meta,val))
                risks[weight,pen]=float(np.mean(fold_risk))
                traces.append(dict(seed=seed,arm=arm,side=side,weight=weight,penalty=pen,brier=risks[weight,pen]))
            weight,pen = min(risks,key=lambda x:(risks[x],x[0],x[1]))
            predictions[arm],replacement,state = train_readout(hx,sx,future,meta,fit,held,weight,pen,
                                                               source[donor] if arm=="paired" else None)
            if arm=="paired":
                predictions["paired_donor_replay"] = replacement
            fitted.update({f"{side}_{arm}_{k}":v for k,v in state.items()})
            selection.append(dict(side=side,seed=seed,arm=arm,weight=weight,penalty=pen,inner_brier=risks[weight,pen]))
        for name,prob in predictions.items():
            scores[f"{side}_{name}"] = prob
            loss,acc = brier_accuracy(prob,future[held])
            lb,ab = parent.by_person(loss,meta,held),parent.by_person(acc,meta,held)
            rows.extend(dict(side=side,seed=seed,method=name,subject=k,brier=lb[k],accuracy=ab[k]) for k in lb.index)
    save_npz_atomic(OUT/f"predictions_{seed}_local.npz",held=held,**scores)
    save_npz_atomic(OUT/f"readouts_{seed}_local.npz",**fitted)
    return rows,selection,traces


def run():
    spec=yaml.safe_load(CONFIG.read_text())
    cfg=parent.read_config(parent.VENDOR_CONFIG)
    shape_root=BASE/"shape_transfer_v1"
    if file_sha256(shape_root/"summary.json") != spec["shape_parent_sha256"]:
        raise ValueError("forecast requires the verified hierarchical shape parent")
    with owner_lock(OUT):
        if (OUT/"summary.json").exists():
            raise FileExistsError("terminal shape-family prediction already exists")
        p=BASE/"direction_vendor_v5_1"
        meta=pd.read_csv(p/"mechanism_events_local.csv")
        inputs=p/"prepared_inputs_local.npz"
        if file_sha256(inputs)!=json.loads((p/"prepared_receipt.json").read_text())["files"][inputs.name]:
            raise ValueError("prepared inputs differ from the parent")
        with np.load(inputs,allow_pickle=False) as f:
            data={k:f[k][meta.source_trial_row] for k in ("eeg","pre","history","target")}
        y=data.pop("target").transpose(0,2,1,3)
        shape,valid=unit_shapes(y.reshape(-1,6,2))
        if not valid.all():
            raise ValueError("this panel requires the complete slots verified by the shape experiment")
        shapes=shape.reshape(y.shape)
        folds,fit,held=parent.partition(meta,cfg)
        seeds=json.loads((shape_root/"summary.json").read_text())["seeds"]
        rows,sel,trace=[],[],[]
        with ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(score_seed,seed,shapes,meta,data,spec,cfg,folds,fit,held,shape_root) for seed in seeds]
            for job in jobs:
                r,s,t=job.result()
                rows.extend(r)
                sel.extend(s)
                trace.extend(t)
        table=pd.DataFrame(rows)
        table.to_csv(OUT/"people_local.csv",index=False)
        pd.DataFrame(trace).to_csv(OUT/"inner_risks.csv",index=False)
        people=table.groupby(["side","subject","method"])[["brier","accuracy"]].mean()
        intervals=[]
        rng=np.random.default_rng(cfg["scoring"]["seed"])
        for side,metric in product(parent.SIDES,("brier","accuracy")):
            wide=people.loc[side][metric].unstack()
            for ref in wide.columns.difference(["paired"]):
                d=(wide[ref]-wide.paired)*(1 if metric=="brier" else -1)
                intervals.append(dict(side=side,metric=metric,reference=ref,**parent.paired_interval(d,4000,rng)))
        payload=dict(status="completed",experiment_id=spec["experiment_id"],scope="reused public development participants",
                     contract_sha256=file_sha256(CONFIG),shape_parent_sha256=spec["shape_parent_sha256"],
                     seeds=seeds,events=meta.groupby("split").size().to_dict(),
                     people=meta.groupby("split").subject.nunique().to_dict(), slots_per_event=8,
                     selection=sel,means=people.groupby(["side","method"]).mean().reset_index().to_dict("records"),paired=intervals)
        parent.atomic(OUT/"summary.json",payload)


if __name__=="__main__":
    run()
