"""Learn a signed-pair four-bit shape book on MIND and transport it unchanged to DLR and CMx."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import yaml

import train_open_mind_direction as parent
from run_dual_component_tokenizer import owner_lock
from src.foundation.hb_binned_shapes import pack4, unit_shapes, unpack4
from src.foundation.hb_shape_polarity import decode, encode, fit_polarity_book, opposite_colors
from src.foundation.hb_trajectory_codec import nearest
from src.utils.io import file_sha256, save_npz_atomic

CONFIG=parent.VENDOR_CONFIG.with_name("open_hb_shape_polarity_v1.yaml")
BASE=parent.ROOT/"experiments/runs/physiology_semantic_tokenizer/open_research"
V=BASE/"20261201_v5"
OUT=V/"hb_shape_polarity_v1"
ARMS=("mind_joint","mind_separate","arithmetic","measured_sign","free_sign","ordinary_reflection")


def measured_shapes(waves, meta):
    shapes,valid=unit_shapes(waves)
    if len(meta)!=len(valid):
        raise ValueError("ledger and measured shapes must have identical support")
    return shapes,meta.loc[valid].reset_index(drop=True),len(meta)


def panels(cfg):
    shape=V/"mind/shape_transfer_v1"
    main=V/"mind/direction_vendor_v5_1"
    dlr=V/"dlr_shape_transport_v1"
    cmx=BASE/"20261201_v4/cmx_transfer/codec"
    checks={shape/"summary.json":cfg["parents"]["mind"],dlr/"summary.json":cfg["parents"]["dlr"],
            **{cmx/k:v for k,v in cfg["cmx_receipts"].items()}}
    dlr_cfg=yaml.safe_load(CONFIG.with_name("open_dlr_shape_transport_v1.yaml").read_text())
    checks.update({V/"dlr_short_codec_v2"/k:v for k,v in dlr_cfg["target_inputs"].items()})
    checks.update({V/k:v for k,v in dlr_cfg["frozen_books"].items()})
    checks[main/"prepared_inputs_local.npz"]=json.loads((main/"prepared_receipt.json").read_text())["files"]["prepared_inputs_local.npz"]
    if any(file_sha256(k)!=v for k,v in checks.items()):
        raise ValueError("a required measured panel differs from its verified parent")
    e=pd.read_csv(main/"mechanism_events_local.csv")
    with np.load(main/"prepared_inputs_local.npz") as a:
        y=a["target"][e.source_trial_row].transpose(0,2,1,3).reshape(-1,6,2)
    slots=e.iloc[np.repeat(np.arange(len(e)),8)].assign(slot=np.tile(np.arange(8),len(e)),cell=np.repeat(np.arange(len(e)),8))
    shapes,meta,total=measured_shapes(y,slots)
    if len(meta)!=total:
        raise ValueError("parent MIND scoring no longer has the same complete shape slots")
    tr,held=(np.flatnonzero(meta.split.eq(k)) for k in ("train","validation"))
    train=shapes[tr]
    weights=parent.participant_weights(meta,tr)
    result={"MIND":(shapes[held],meta.iloc[held].rename(columns={"subject":"person"}).reset_index(drop=True),len(held))}
    paths=pd.read_csv(dlr/"slots_local.csv")
    with np.load(V/"dlr_short_codec_v2/prepared.npz") as a:
        field=a["waves"][paths.event_row,paths.slot].reshape(-1,6,10,2).mean(2,dtype=np.float64)
    for kind in ("long","short"):
        take=paths.path_group.eq(kind).to_numpy()
        result["DLR_"+kind]=measured_shapes(field[take],paths.loc[take].rename(columns={"event_row":"cell"}))
    support=pd.read_csv(cmx/"assessment_support.csv")
    kept=support[support.status.eq("scored")].reset_index(drop=True)
    with np.load(cmx/"assessment_clips.npz",allow_pickle=False) as a:
        np.testing.assert_array_equal(a["key"],kept[["subject","site","clip"]].to_numpy(dtype=str))
        field=a["measured"].reshape(-1,6,10,2).mean(2,dtype=np.float64)
    result["CMx"]=measured_shapes(field,kept.rename(columns={"subject":"person","site":"cell"}))
    return train,weights,result


def evaluate_seed(seed,train,weights,panels_):
    original=V/f"mind/shape_transfer_v1/books_{seed}_local.npz"
    with np.load(original,allow_pickle=False) as b:
        books={"mind_joint":b["fitted_mind_joint"],"mind_separate":b["fitted_mind_separate"],"arithmetic":b["frozen_arithmetic"]}
    folded=fit_polarity_book(train,weights,seed,align_training=True)
    ordinary=fit_polarity_book(train,weights,seed,align_training=False)
    books.update(measured_sign=folded,free_sign=folded,ordinary_reflection=ordinary)
    save_npz_atomic(OUT/f"books_{seed}_local.npz",folded=folded,ordinary=ordinary)
    rows=[]
    for domain,(shapes,meta,_) in panels_.items():
        packets={}
        for arm in ARMS:
            book=books[arm]
            ids=(encode(shapes,book,measured_sign=arm=="measured_sign") if len(book)==8
                 else nearest(shapes.reshape(-1,12),book.reshape(16,12)))
            packets[arm]=pack4(ids)
        file=OUT/f"{domain}_{seed}_local.npz"
        save_npz_atomic(file,**packets)
        r=(shapes[:,:,0]*shapes[:,:,1]).mean(1)
        with np.load(file,allow_pickle=False) as payload:
            for arm in ARMS:
                book=books[arm]
                code=unpack4(payload[arm],len(shapes))
                recon=decode(code,book) if len(book)==8 else book[code]
                if arm=="measured_sign":
                    np.testing.assert_array_equal(opposite_colors(recon),opposite_colors(shapes))
                rhat=(recon[:,:,0]*recon[:,:,1]).mean(1)
                scored=meta[["person","cell"]].assign(
                    shape_mse=((recon-shapes)**2).mean((1,2),dtype=float),
                    waveform_r=(recon*shapes).mean((1,2),dtype=float),
                    correlation_mse=np.square(r-rhat), sign_agreement=(r<0)==(rhat<0),
                    measured_color_r=r, nonnegative_fraction=r>=0)
                means=scored.groupby(["person","cell"]).mean().groupby(level="person").mean()
                rows.append(means.reset_index().assign(domain=domain,arm=arm,seed=seed))
    return pd.concat(rows,ignore_index=True)


def run():
    cfg=yaml.safe_load(CONFIG.read_text())
    with owner_lock(OUT):
        if (OUT/"summary.json").exists():
            raise FileExistsError("completed polarity-code experiment already exists")
        train,weights,data=panels(cfg)
        seeds=(1301,1327,1361)
        with ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(evaluate_seed,seed,train,weights,data) for seed in seeds]
            scores=pd.concat([job.result() for job in jobs],ignore_index=True)
        scores.to_csv(OUT/"people_local.csv",index=False)
        metrics=["shape_mse","waveform_r","correlation_mse","sign_agreement","measured_color_r","nonnegative_fraction"]
        people=scores.groupby(["domain","arm","person"])[metrics].mean()
        means=people.groupby(["domain","arm"]).mean()
        rng=np.random.default_rng(61205)
        contrasts=[]
        for domain in data:
            wide=people.loc[domain].shape_mse.unstack("arm")
            for ref in wide.columns.difference(["measured_sign"]):
                contrasts.append(dict(domain=domain,reference=ref,**parent.paired_interval(
                    wide[ref]-wide.measured_sign,4000,rng)))
        fig,axes=plt.subplots(1,2,figsize=(9.5,3.8),layout="constrained")
        shape=means.shape_mse.unstack("arm").loc[list(data)]
        shape[["mind_joint","measured_sign","free_sign","arithmetic"]].rename(columns={
            "mind_joint":"MIND joint","measured_sign":"Measured sign + shape","free_sign":"Free reflection",
            "arithmetic":"Frozen arithmetic"}).plot.barh(ax=axes[0],color=["#697d8f","#18776e","#aa693e","#a74b69"],width=.78)
        axes[0].set(xlabel="Normalized shape MSE",ylabel="")
        axes[0].legend(fontsize=7)
        q=means.xs("measured_sign",level="arm").loc[list(data)]
        axes[1].barh(q.index,q.nonnegative_fraction,color="#4c8192")
        axes[1].set(xlim=(0,1),xlabel="Fraction with nonnegative measured color correlation")
        fig.savefig(OUT/"cross_instrument_shapes.png",dpi=240)
        plt.close(fig)
        result=dict(status="completed",experiment_id=cfg["experiment_id"],contract_sha256=file_sha256(CONFIG),
                    training_people=13,training_slots=len(train),seeds=seeds,source_fit="MIND fitting participants only",
                    planned_and_scored={name:dict(input_slots=planned,valid_shapes=len(shapes),people=meta.person.nunique(),
                                                  four_bit_bytes_per_book=(len(shapes)+1)//2)
                                        for name,(shapes,meta,planned) in data.items()},
                    means=means.reset_index().to_dict("records"),paired_shape_mse=contrasts)
        parent.atomic(OUT/"summary.json",result)


if __name__=="__main__":
    run()
