"""Replay the frozen MIND four-bit Hb morphology codebooks on an independent optical acquisition."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import yaml

from run_dual_component_tokenizer import owner_lock
from src.foundation.hb_binned_shapes import pack4, unit_shapes, unpack4
from src.foundation.hb_short_codec import SHORT_PATHS
from src.foundation.hb_trajectory_codec import nearest
from src.utils.io import file_sha256, save_npz_atomic

ROOT=Path(__file__).resolve().parents[2]
CFG=ROOT/"experiments/configs/physiology_semantic_tokenizer/open_dlr_shape_transport_v1.yaml"
BASE=ROOT/"experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5"
TARGET=BASE/"dlr_short_codec_v2"
OUT=BASE/"dlr_shape_transport_v1"


def dlr_shapes(waves):
    if waves.ndim!=4 or waves.shape[1:]!=(25,60,2):
        raise ValueError("DLR requires 25 paired paths and sixty native-grid samples per six seconds")
    observed=np.isfinite(waves)
    valid=observed.all((2,3))
    if np.any(valid != observed.any((2,3))):
        raise ValueError("partially observed paths cannot be interpolated")
    binned=waves.reshape(len(waves),25,6,10,2).mean(3,dtype=np.float64)
    shapes,complete=unit_shapes(binned.reshape(-1,6,2))
    return shapes, complete.reshape(len(waves),25), valid


def one_seed(seed,shape,meta):
    with (np.load(BASE/f"mind/shape_transfer_v1/books_{seed}_local.npz",allow_pickle=False) as paired,
          np.load(BASE/f"mind/shape_color_pairing_v1/books_{seed}_local.npz",allow_pickle=False) as shuffled):
        books={"mind_paired":paired["fitted_mind_joint"],"mind_separate":paired["fitted_mind_separate"],
               "arithmetic":paired["frozen_arithmetic"],**{name:shuffled[name] for name in shuffled}}
    packets={k:pack4(nearest(shape.reshape(len(shape),-1),book.reshape(16,12))) for k,book in books.items()}
    file=OUT/f"packets_{seed}_local.npz"
    save_npz_atomic(file,**packets)
    rows=[]
    with np.load(file,allow_pickle=False) as payload:
        for name,book in books.items():
            ids=unpack4(payload[name],len(meta))
            pred=book[ids]
            mse=((pred-shape)**2).mean((1,2),dtype=np.float64)
            corr=(pred*shape).mean((1,2),dtype=np.float64)
            np.testing.assert_allclose(mse,2-2*corr,atol=5e-7)
            color=np.square((pred[:,:,0]*pred[:,:,1]).mean(1)-(shape[:,:,0]*shape[:,:,1]).mean(1))
            f=meta.assign(shape_mse=mse,shape_r=corr,color_correlation_mse=color)
            event=f.groupby(["path_group","person","event_row"])[["shape_mse","shape_r","color_correlation_mse"]].mean()
            person=event.groupby(["path_group","person"]).mean().reset_index()
            person=person.assign(seed=seed,arm="mind_mispaired" if name.startswith("shift_") else name,book=name)
            rows.append(person)
    return pd.concat(rows,ignore_index=True)


def run():
    scope=yaml.safe_load(CFG.read_text())
    checks={BASE/"mind/shape_transfer_v1/summary.json":scope["source_shape_sha256"],
            BASE/"mind/shape_color_pairing_v1/summary.json":scope["source_color_sha256"],
            TARGET/"verification.json":scope["target_verification_sha256"],
            **{BASE/p:sha for p,sha in scope["frozen_books"].items()},
            **{TARGET/p:sha for p,sha in scope["target_inputs"].items()}}
    if any(file_sha256(path)!=v for path,v in checks.items()):
        raise ValueError("source, controls or target do not match their frozen identities")
    with owner_lock(OUT):
        if (OUT/"summary.json").exists():
            raise FileExistsError("terminal cross-instrument shape replay already exists")
        with np.load(TARGET/"prepared.npz",allow_pickle=False) as a:
            shape,select,valid=dlr_shapes(a["waves"])
        ledger=pd.read_csv(TARGET/"support.csv",dtype={"subject":str})
        np.testing.assert_array_equal(ledger.valid_short,valid[:,:SHORT_PATHS].sum(1))
        np.testing.assert_array_equal(ledger.valid_long,valid[:,SHORT_PATHS:].sum(1))
        event,slot=np.where(select)
        meta=pd.DataFrame(dict(event_row=event,person=ledger.subject.to_numpy()[event],slot=slot,
                               path_group=np.where(slot<SHORT_PATHS,"short","long")))
        meta.to_csv(OUT/"slots_local.csv",index=False)
        with ThreadPoolExecutor(3) as pool:
            tasks=[pool.submit(one_seed,seed,shape,meta) for seed in (1301,1327,1361)]
            table=pd.concat([task.result() for task in tasks],ignore_index=True)
        table.to_csv(OUT/"people_local.csv",index=False)
        if set(table.arm)!=set(scope["arms"]):
            raise ValueError("unexpected frozen codebooks")
        metrics=["shape_mse","shape_r","color_correlation_mse"]
        per_seed=table.groupby(["path_group","person","seed","arm"])[metrics].mean()
        per=per_seed.groupby(["path_group","person","arm"]).mean()
        rng=np.random.default_rng(61205)
        comparisons=[]
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.05),layout="constrained",sharey=True)
        for side,axis in zip(("long","short"),axes,strict=True):
            for metric in ("shape_mse","color_correlation_mse"):
                wide=per.loc[side][metric].unstack()
                for j,ref in enumerate(("mind_mispaired","mind_separate","arithmetic")):
                    gain=(wide[ref]-wide["mind_paired"]).to_numpy()
                    draws=rng.integers(len(gain),size=(4000,len(gain)))
                    ci=np.quantile(gain[draws].mean(1),(.025,.975)).tolist()
                    comparisons.append(dict(path_group=side,metric=metric,reference=ref,mean_gain=float(gain.mean()),
                                            favorable=int((gain>0).sum()),people=len(gain),paired_95=ci))
                    if metric=="shape_mse":
                        axis.scatter(gain,np.full(len(gain),j),color="#386f9e",s=20,alpha=.75)
                        axis.scatter(gain.mean(),j,marker="D",color="#ac493e",s=40)
            axis.axvline(0,color=".3",lw=.8,ls="--")
            axis.set(title=f"DLR {side}-distance paths",xlabel="Reference minus paired-book shape MSE",
                     yticks=[0,1,2],yticklabels=["MIND mispaired","MIND separate","Arithmetic"])
        fig.savefig(OUT/"paired_transport.png",dpi=240)
        plt.close(fig)
        result=dict(status="completed",experiment_id=scope["experiment_id"],contract_sha256=file_sha256(CFG),
                    people=int(ledger.subject.nunique()),events=len(ledger),path_capacity_per_event=25,
                    admissible_by_source={"short":int(valid[:,:SHORT_PATHS].sum()),"long":int(valid[:,SHORT_PATHS:].sum())},
                    eligible_shapes=meta.groupby("path_group").size().to_dict(),bits_per_eligible_shape=4,
                    bytes_per_book=(len(meta)+1)//2,source_fitting_on_dlr=False,source_books=scope["frozen_books"],
                    means=per.groupby(["path_group","arm"]).mean().reset_index().to_dict("records"),paired=comparisons)
        pending=OUT/"summary.pending"
        pending.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        pending.replace(OUT/"summary.json")


if __name__=="__main__":
    run()
