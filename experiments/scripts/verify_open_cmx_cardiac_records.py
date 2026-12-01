"""Rebuild the held record estimates from stored coefficients, and independently recompute person scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.foundation.cardiac_rate import CardiacRateReadout, RateEvidence
from src.utils.io import file_sha256

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"experiments/configs/physiology_semantic_tokenizer/open_cmx_record_cardiac_v1.yaml"
IDENTITY=["subject","session","task"]


def macro(table,key):
    by_visit=table.groupby(["subject","session"])[key].mean()
    return by_visit.groupby("subject").mean()


def verify(path,cfg,summary,support,pack):
    r=summary["supports"][support]
    if r["status"]!="completed":
        return dict(status=r["status"],records_probed=0)
    m=pd.read_csv(path/f"{support}_support_local.csv")
    ledger=pd.read_csv(path/f"{support}_predictions_local.csv",float_precision="round_trip")
    held=np.flatnonzero(m.scored_validation)
    donor=m.donor_row.to_numpy(int)
    target=m[f"{support}_target_bpm"].to_numpy(float)
    same=m.iloc[held].reset_index(drop=True)
    other=m.iloc[donor[held]].reset_index(drop=True)
    assert (same.subject!=other.subject).all()
    pd.testing.assert_frame_equal(same[["task","session","split"]],other[["task","session","split"]])
    ordered=pd.MultiIndex.from_frame(same[IDENTITY])
    if not np.array_equal(ordered.unique(),ordered):
        raise ValueError("external record identity is not unique")
    sources={}
    for name in ("eeg","optical","eeg_car"):
        k=f"{support}_{name}_"
        sources[name]=[RateEvidence(a,b) if ok else None for a,b,ok in zip(
            pack[k+"scores"],pack[k+"quality"],pack[k+"available"],strict=True)]
    def estimates(method):
        rows=ledger[ledger.method.eq(method)].set_index(IDENTITY).loc[ordered]
        np.testing.assert_allclose(rows.measured,target[held],rtol=1e-12)
        return rows.estimated.to_numpy()
    raw_count=0
    for arm in cfg["training"]["arms"]:
        with np.load(path/f"{support}_{arm}_local.npz",allow_pickle=False) as ck:
            model=CardiacRateReadout(ck["coefficients"],bool(ck["waveforms"].item()))
        eeg=(([None]*len(held)) if arm=="optical" else [sources[
            "eeg_car" if arm in ("eeg_common_removed","fusion_common_removed") else "eeg"][i]
            for i in (donor[held] if arm=="donor_eeg_fit" else held)])
        optical=(([None]*len(held)) if arm in ("eeg","eeg_common_removed") else
                 [sources["optical"][i] for i in (donor[held] if arm=="donor_optical_fit" else held)])
        np.testing.assert_array_equal(model.predict(eeg,optical),estimates(arm))
        raw_count+=len(held)
        if arm=="fusion":
            for prefix,map_key in (("other_person","donor_row"),("other_task","other_task_row")):
                ix=m[map_key].to_numpy(int)[held]
                np.testing.assert_array_equal(model.predict([sources["eeg"][i] for i in ix],optical),
                                              estimates("replay_"+prefix+"_eeg"))
                np.testing.assert_array_equal(model.predict(eeg,[sources["optical"][i] for i in ix]),
                                              estimates("replay_"+prefix+"_optical"))
                raw_count+=2*len(held)
    for method,rows in ledger.groupby("method"):
        delta=rows.estimated-rows.measured
        a=macro(rows.assign(error=delta.abs()),"error")
        b=macro(rows.assign(error=delta),"error")
        c=np.sqrt(macro(rows.assign(error=delta**2),"error"))
        v=r["metrics"][method]
        np.testing.assert_allclose([a.mean(),b.mean(),c.mean()],[v["mae_bpm"],v["bias_bpm"],v["rmse_bpm"]],rtol=1e-10)
    measured=same[IDENTITY].assign(bpm=target[held]).pivot(index=["subject","session"],columns="task",values="bpm")
    measured=measured.dropna()
    changes=measured.nbackarithmetic-measured.mentalarithmetic if len(measured) else pd.Series(dtype=float)
    physical_precision={}
    for key in ("selected_eeg","selected_optical","fusion","physical_pooled_fusion"):
        pred=estimates(key)
        physical_precision[key]=dict(median_abs_record_error_bpm=float(np.median(np.abs(pred-target[held]))),
            within_3_bpm_records=int((np.abs(pred-target[held])<=3).sum()),
            within_5_bpm_records=int((np.abs(pred-target[held])<=5).sum()))
    return dict(status="verified",records=len(held),people=same.subject.nunique(),retained_predictions_checked=len(ledger),
                checkpoint_predictions_replayed=raw_count,methods_checked=ledger.method.nunique(),
                held_reference_bpm_min_median_max=np.quantile(target[held],[0,.5,1]).tolist(),
                paired_tasks=dict(complete_pairs=len(changes),positive_rate_change=int((changes>0).sum()),
                    mean_signed_rate_change_bpm=float(changes.mean()) if len(changes) else None,
                    median_absolute_rate_change_bpm=float(changes.abs().median()) if len(changes) else None),
                operational_errors=physical_precision)


def main():
    cfg=yaml.safe_load(CONFIG.read_text())
    d=ROOT/cfg["output"]
    s=json.loads((d/"summary.json").read_text())
    with np.load(d/"prepared.npz",allow_pickle=False) as p:
        checks={k:verify(d,cfg,s,k,p) for k in ("full","central")}
    report=dict(status="passed",scope="Independent replay of record-level held estimates, underlying coefficients, and participant macro errors.",
                summary_sha256=file_sha256(d/"summary.json"),checks=checks)
    dest=d/"verification.json"
    if dest.exists() and json.loads(dest.read_text())!=report:
        raise ValueError("verification differs from the retained result")
    if not dest.exists():
        tmp=dest.with_suffix(".pending")
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        tmp.replace(dest)


if __name__=="__main__":
    main()
