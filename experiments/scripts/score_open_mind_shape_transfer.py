"""Transport the frozen arithmetic shape families to native one-second MIND optical bins."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import yaml

import train_open_mind_direction as parent
from run_dual_component_tokenizer import owner_lock
from src.foundation.hb_trajectory_codec import fit_book, nearest
from src.utils.io import file_sha256, save_npz_atomic

CONFIG = parent.VENDOR_CONFIG.with_name("open_mind_shape_transfer_v1.yaml")
BASE = parent.ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research"
MIND = BASE / "20261201_v5/mind"
OUT = MIND / "shape_transfer_v1"


def unit_shapes(values):
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values).all((1,2)) & (np.ptp(values,axis=1) > 0).all(1)
    centered = values[valid] - values[valid].mean(1, keepdims=True)
    return (centered / np.sqrt((centered**2).mean(1, keepdims=True))).astype(np.float32), valid


def normalize_book(x):
    book, valid = unit_shapes(x)
    if not valid.all():
        raise ValueError("flat or missing shape centroid")
    return book


def pack4(ids):
    if ids.dtype != np.uint8 or ids.ndim != 1 or (ids >= 16).any():
        raise ValueError("expected four-bit shape IDs")
    padded = np.pad(ids, (0, len(ids) % 2))
    return (padded[::2] << 4) | padded[1::2]


def unpack4(packed, count):
    if packed.dtype != np.uint8 or packed.ndim != 1 or len(packed)!=(count+1)//2:
        raise ValueError("wrong shape payload size")
    if count % 2 and packed[-1] & 15:
        raise ValueError("nonzero terminal nibble")
    return np.column_stack((packed >> 4, packed & 15)).ravel()[:count]


def site_mean(meta, values):
    f = meta[["subject","run","session","value","trial_ordinal"]].copy()
    f["score"] = values
    event = f.groupby(["subject","run","session","value","trial_ordinal"]).score.mean()
    group = event.groupby(level=["subject","run","session","value"]).mean()
    return group.groupby(level=["subject","run","session"]).mean().groupby(level=["subject","run"]).mean().groupby(level="subject").mean()


def align(first, second):
    distances = ((first[:, None] - second[None])**2).mean(axis=(2,3))
    anchor, target = linear_sum_assignment(distances)
    mapping = np.empty(len(target), dtype=np.uint8)
    mapping[target] = anchor
    return mapping


def fitted_books(x, weights, seed):
    def fit(values, size):
        centroid, _ = fit_book(values.reshape(len(values),-1), weights, size, seed, 100)
        return normalize_book(centroid.reshape(size, *values.shape[1:]))
    joint = fit(x,16)
    colors = [fit(x[:,:,k:k+1],4) for k in range(2)]
    separate = np.stack([np.concatenate((a,b), axis=-1) for a in colors[0] for b in colors[1]])
    return joint, separate


def one_seed(cfg, seed, x, tr, held, meta):
    src = BASE / "20261201_v4" / cfg["source"] / str(seed)
    if file_sha256(src/"arrays.npz") != json.loads((src/"done.json").read_text())["checkpoint_sha256"]:
        raise ValueError("MA source book differs from its fit receipt")
    with np.load(src/"arrays.npz",allow_pickle=False) as fit:
        frozen = normalize_book(fit["shapes"].reshape(16,6,10,2).mean(2))
    weights = parent.participant_weights(meta, tr)
    joint, separate = fitted_books(x[tr],weights,seed)
    books = dict(frozen_arithmetic=frozen, permuted_source_time=frozen[:,cfg["permutation"]],
                 fitted_mind_joint=joint, fitted_mind_separate=separate)
    if list(books) != cfg["controls"]:
        raise ValueError("shape controls differ from the contract")
    packed = {name:pack4(nearest(x[held].reshape(len(held),-1),book.reshape(16,-1))) for name,book in books.items()}
    dest = OUT / f"held_codes_{seed}_local.npz"
    save_npz_atomic(dest, **packed)
    save_npz_atomic(OUT/f"books_{seed}_local.npz", **books)
    people, ids = [], {}
    with np.load(dest,allow_pickle=False) as pay:
        for name,book in books.items():
            codes = unpack4(pay[name],len(held))
            ids[name] = codes
            recon = book[codes]
            squared = ((recon - x[held])**2).mean((1,2),dtype=np.float64)
            corr = (recon*x[held]).mean((1,2),dtype=np.float64)
            np.testing.assert_allclose(squared, 2-2*corr, atol=5e-7)
            m = meta.iloc[held]
            scores = site_mean(m,squared)
            corrs = site_mean(m,corr)
            for p in scores.index:
                people.append(dict(subject=p, method=name, seed=seed, nmse=scores[p], correlation=corrs[p],
                                   families=len(np.unique(codes[m.subject.eq(p)]))))
    return dict(seed=seed, books=books, ids=ids, rows=people, source_sha256=file_sha256(src/"arrays.npz"))


def color_agreement(first, second, method, m):
    mapping = align(first["books"][method], second["books"][method])
    a, b = first["ids"][method], mapping[second["ids"][method]]
    frame = m.copy().reset_index(drop=True)
    expected = np.empty(len(frame))
    for indexes in frame.groupby(["subject","run","session","value","slot"]).indices.values():
        ca = np.bincount(a[indexes],minlength=16) / len(indexes)
        cb = np.bincount(b[indexes],minlength=16) / len(indexes)
        expected[indexes] = ca @ cb
    real = site_mean(frame,(a==b).astype(float))
    chance = site_mean(frame,expected)
    return [dict(subject=p, method=method, seeds=f"{first['seed']}-{second['seed']}",
                 agreement=real[p], chance=chance[p]) for p in real.index]


def render(fits, table, axpath):
    fig, grid = plt.subplots(2, 4, figsize=(9.4, 4.4), layout="constrained",
                             sharex=True, sharey=True)
    fit = fits[0]
    codes = fit["ids"]["frozen_arithmetic"]
    nearest_ids = np.bincount(codes,minlength=16).argsort(kind="stable")[::-1][:4]
    for col,k in enumerate(nearest_ids):
        for row,(label, trace) in enumerate((("MA prototype",fit["books"]["frozen_arithmetic"][k]),
                                              ("MIND held",table[codes==k].mean(0)))):
            ax=grid[row,col]
            ax.plot(np.arange(6,12),trace[:,0],label="HbO",color="#a7483c")
            ax.plot(np.arange(6,12),trace[:,1],label="HbR",color="#266c94",ls="--")
            ax.axhline(0,color=".7",lw=.5)
            if row==0: ax.set_title(f"Family {k} | n = {sum(codes==k)}")
            else: ax.set_xlabel("Bin center (s)")
            if col==0: ax.set_ylabel(label+"\nshape (RMS units)")
    grid[0,0].legend(fontsize=8)
    fig.savefig(axpath,dpi=240)
    plt.close(fig)


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    p = MIND / cfg["parent"]
    if file_sha256(p/"summary.json") != cfg["parent_summary_sha256"]:
        raise ValueError("wrong MIND parent")
    with owner_lock(OUT):
        if (OUT/"summary.json").exists():
            raise FileExistsError("completed shape transport already exists")
        events = pd.read_csv(p/"mechanism_events_local.csv")
        inp = p/"prepared_inputs_local.npz"
        if file_sha256(inp) != json.loads((p/"prepared_receipt.json").read_text())["files"][inp.name]:
            raise ValueError("MIND prepared source changed")
        with np.load(inp,allow_pickle=False) as data:
            y = data["target"][events.source_trial_row].transpose(0,2,1,3)
        n, sites, bins, colors = y.shape
        if (sites,bins,colors)!=(8,6,2):
            raise ValueError("shape transfer requires eight source-matched sites and six measured bins")
        x, valid = unit_shapes(y.reshape(-1,6,2))
        meta = events.iloc[np.repeat(np.arange(n),sites)].assign(slot=np.tile(np.arange(sites),n))
        planned = meta.groupby("split").size().to_dict()
        meta = meta.loc[valid].reset_index(drop=True)
        tr, held = (np.flatnonzero(meta.split.eq(s)) for s in ("train","validation"))
        if set(meta.subject.iloc[tr]) & set(meta.subject.iloc[held]):
            raise ValueError("overlap across fits and scoring")
        meta[["subject","run","session","trial_ordinal","slot","value","split"]].to_csv(OUT/"shape_slots_local.csv",index=False)
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(one_seed,cfg,seed,x,tr,held,meta) for seed in cfg["source_seeds"]]
            fits = [j.result() for j in jobs]
        people = pd.DataFrame([r for fit in fits for r in fit["rows"]])
        people.to_csv(OUT/"people_local.csv",index=False)
        repro = pd.DataFrame([r for a,b in combinations(fits,2) for m in cfg["controls"]
                              for r in color_agreement(a,b,m,meta.iloc[held])])
        repro.to_csv(OUT/"seed_agreement_local.csv",index=False)
        averages = people.groupby(["method","subject"])[["nmse","correlation","families"]].mean()
        table = averages.nmse.unstack("method")
        rng = np.random.default_rng(61205)
        paired = {name:parent.paired_interval(table[name]-table.frozen_arithmetic,4000,rng)
                  for name in table if name!="frozen_arithmetic"}
        agreement = repro.groupby(["subject","method"])[["agreement","chance"]].mean().groupby("method").mean()
        render(fits,x[held],OUT/"shape_families.png")
        payload = dict(status="completed", experiment_id=cfg["experiment_id"], contract_sha256=file_sha256(CONFIG),
            parent_sha256=cfg["parent_summary_sha256"], source_checkpoints={str(f["seed"]):f["source_sha256"] for f in fits},
            planned_slots=planned, valid_slots=meta.groupby("split").size().to_dict(),
            people=meta.groupby("split").subject.nunique().to_dict(), held_events=int(events.split.eq("validation").sum()),
            payload_bytes_per_seed_and_method=(len(held)+1)//2, seeds=cfg["source_seeds"],
            means=averages.groupby("method").mean().to_dict(orient="index"), paired=paired, seed_agreement=agreement.to_dict(orient="index"))
        parent.atomic(OUT/"summary.json",payload)


if __name__=="__main__":
    run()
