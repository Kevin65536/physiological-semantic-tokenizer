"""Shared evidence joins and plot conventions for the 48 static views."""

from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from export_span_atlas import BRANCH, PARENT, expanded, native, read, roster
from src.analysis.span_atlas import slopes, spectrum

COL = ["#076b78", "#b9572a", "#703d7b", "#457656"]
HB = ["#b5473a", "#2166a0"]
TASK = {"mental_arithmetic": "心算", "motor_imagery": "运动想象", "nback": "n-back", "wg": "词生成"}
PATH = ("SS", "SO", "OS", "OO")
T = np.arange(15) * 2 - 5


def fig(rows=1, cols=2, **kw):
    f, a = plt.subplots(rows, cols, figsize=(13, 5.55), squeeze=False, layout="constrained", **kw)
    return f, a.ravel()


def matrix(ax, x, title, xlabel="", ylabel="", **kw):
    im = ax.imshow(x, aspect="auto", interpolation="nearest", **kw)
    ax.figure.colorbar(im, ax=ax, shrink=0.72, pad=0.02)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return im


def stripes(ax, v, title="四流词族", extent=(-5, 25)):
    ax.imshow(
        v, aspect="auto", interpolation="nearest", extent=(*extent, 3.5, -0.5), cmap="tab10", vmin=0, vmax=9
    )
    for i, row in enumerate(v):
        for j, value in enumerate(row):
            ax.text(
                extent[0] + (j + 0.5) * (extent[1] - extent[0]) / len(row),
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                bbox=dict(facecolor="#333333", alpha=0.35, pad=0, edgecolor="none"),
            )
    ax.set(yticks=np.arange(4), yticklabels=BRANCH, xlabel="相对事件标记 (s)", title=title)


def trace(ax, y, rate, labels, colors=None, start=0, title="", unit=""):
    y = np.asarray(y).reshape(-1, len(labels))
    for j, label in enumerate(labels):
        ax.plot(
            start + np.arange(len(y)) / rate,
            y[:, j],
            label=label,
            color=(colors or COL)[j],
            lw=1.25,
            ls="--" if label in ("O", "整数解码", "HbR") else "-",
        )
    ax.set(title=title, xlabel="时间 (s)", ylabel=unit)
    ax.legend(fontsize=8)


def grouped_wave(ax, array, people, rate, label):
    t = np.arange(array.shape[1]) / rate
    lo, hi = np.percentile(array, [10, 90], axis=0)
    ax.fill_between(t, lo, hi, color="#bccbd3", alpha=0.65, label="成员 P10–P90")
    for who in np.unique(people):
        ax.plot(t, array[people == who].mean(0), lw=1, label=str(who))
    ax.set(title=label, xlabel="片段内时间 (s)")
    ax.legend(fontsize=7, ncol=2)


def native_mean(x):
    n = np.isfinite(x).sum(axis=0)
    return np.divide(np.nansum(x, axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)


class Evidence:
    def __init__(self, replay):
        self.replay = Path(replay)
        self.folder = self.replay / "seed_17"
        for seed in (17, 43):
            s = read(self.replay / f"seed_{seed}/complete.json")
            if s["pilot"] or s["seed"] != seed:
                raise ValueError("full retained replay required")
        self.meta, self.ids, self.maps = roster(17)
        _, self.ids43, self.maps43 = roster(43)
        self.fam = np.stack([m[self.ids[:, i]] for i, m in enumerate(self.maps)], axis=1)
        self.train = self.meta.split.eq("train").to_numpy()
        self.dev = ~self.train
        self.ma = self.meta.task.eq("mental_arithmetic").to_numpy()
        self.tr = np.flatnonzero(self.train & self.ma)
        self.dv = np.flatnonzero(self.dev & self.ma)
        self.people = self.meta.subject.to_numpy()
        self.data = {
            (m, k): np.load(self.folder / f"{m}{k}.npy", mmap_mode="r")
            for m in range(2)
            for k in ("x", "S", "O")
        }
        self.scale = np.load(self.folder / "scale.npy")
        self.books = dict(np.load(self.folder / "books.npz"))
        self.fit = PARENT / "fits/joint_17"
        self.anchors = pd.read_csv(self.folder / "teacher.csv")
        self.members = pd.read_csv(self.fit / "members.csv")
        self.selected = pd.read_csv(self.fit / "selected.csv")
        self.ex = self.members.iloc[0]
        self.e = int(self.ex.event_index)
        self.site = int(self.ex.site)
        self.reader_events = sorted(int(p.stem.split("_")[-1]) for p in self.folder.glob("reader_*.npz"))
        self.reader_event = self.reader_events[0]
        self.context = dict(np.load(self.folder / f"reader_{self.reader_event}.npz"))
        self.exact = pd.read_csv(PARENT / "exact_bigram_people.csv")
        self.cross = read(native.OUT / "evaluation_v1/summary.json")
        self.summary = read(PARENT / "summary.json")
        self.attr = {}
        self.err = {}
        for m in range(2):
            feats = []
            errors = []
            for i in range(0, len(self.meta), 64):
                sl = slice(i, i + 64)
                x = self.data[m, "x"][sl]
                scale = self.scale[sl, m, :, None, None]
                raw = x * scale
                rms = np.sqrt(np.mean(raw**2, axis=-1))
                if m:
                    v = slopes(raw)
                    feats.append(np.stack((rms, v[..., 0], v[..., 1]), axis=-1))
                else:
                    hz, p = spectrum(raw)
                    peak = hz[(hz >= 2) & (hz <= 40)][p[..., (hz >= 2) & (hz <= 40)].argmax(-1)]
                    alpha = p[..., (hz >= 8) & (hz <= 13)].sum(-1) * 0.5
                    feats.append(np.stack((rms, alpha, peak), axis=-1))
                delta = (self.data[m, "S"][sl] + self.data[m, "O"][sl] - x) * scale
                errors.append(np.sqrt(np.mean(delta**2, axis=-1)))
            self.attr[m] = np.concatenate(feats)
            self.err[m] = np.concatenate(errors)
        self.words = [np.bincount(self.ids[self.tr, b, 0].ravel()).argmax() for b in range(4)]
        self.focal = int(np.bincount(self.fam[self.tr, 2, 0].ravel()).argmax())

    def wave(self, m, k="x", e=None, site=None):
        e = self.e if e is None else e
        site = self.site if site is None else site
        return (
            self.data[m, k][e, site] * self.scale[e, m, site, None, None]
            if np.ndim(e)
            else self.data[m, k][e, site] * self.scale[e, m, site]
        )

    def matches(self, b, word=None, site=0):
        e, t = np.where(self.ids[self.dv, b, site] == (self.words[b] if word is None else word))
        return self.dv[e], t

    @cached_property
    def dictionary(self):
        b = 0
        counts = np.bincount(self.ids[self.tr, b, 0].ravel(), minlength=len(self.maps[b]))
        ids = np.argsort(-counts, kind="stable")[:32]
        # Selection, order and layout use training only. Held words without members remain NaN.
        vec = self.books[str(b)][ids]
        u, s, _ = np.linalg.svd(vec - vec.mean(0), full_matrices=False)
        layout = u[:, :2] * s[:2]
        order = np.argsort(layout[:, 0])
        ids, vec, layout = ids[order], vec[order], layout[order]
        features = []
        waves = []
        dec = []
        psds = []
        n = []
        error = []
        for word in ids:
            e, t = self.matches(b, word)
            n.append(len(np.unique(self.people[e])))
            if not len(e):
                features.append([np.nan] * 3)
                waves.append(np.full(400, np.nan))
                dec.append(np.full(400, np.nan))
                psds.append(np.full(201, np.nan))
                error.append(np.nan)
                continue
            x = self.data[0, "x"][e, 0, t] * self.scale[e, 0, 0, None]
            d = self.data[0, "S"][e, 0, t] * self.scale[e, 0, 0, None]
            attr = self.attr[0][e, 0, t]
            ps = spectrum(x)[1]

            def person_mean(a):
                return np.mean([a[self.people[e] == p].mean(0) for p in np.unique(self.people[e])], 0)

            features.append(person_mean(attr))
            waves.append(person_mean(x))
            dec.append(person_mean(d))
            psds.append(person_mean(ps))
            error.append(person_mean(self.err[0][e, 0, t]))
        return dict(
            ids=ids,
            vec=vec,
            layout=layout,
            attr=np.array(features),
            wave=np.array(waves),
            dec=np.array(dec),
            psd=np.array(psds),
            n=np.array(n),
            error=np.array(error),
            dist=squareform(pdist(vec)),
            counts=counts[ids],
        )

    def ledger(self, out):
        for seed, ids, maps in ((17, self.ids, self.maps), (43, self.ids43, self.maps43)):
            file = out / f"emissions_{seed}.csv.gz"
            # Four branch blocks, preserving the original event index and physical sample clock.
            import gzip

            with gzip.open(file, "wt", compresslevel=1) as fh:
                for b in range(4):
                    m = b // 2
                    e, s, t = np.indices(ids[:, b].shape).reshape(3, -1)
                    z = self.meta.iloc[e][
                        ["dataset", "subject", "record", "split", "condition", "task", "id"]
                    ].reset_index(drop=True)
                    z["event_index"] = e
                    z["site_index"] = s
                    z["slot"] = t
                    z["site"] = [expanded.CFG["sites"][task][m][k] for task, k in zip(z.task, s)]
                    z["context_start_s"] = self.meta[("eeg_start", "hb_start")[m]].to_numpy()[e]
                    z["context_end_s"] = z.context_start_s + 30
                    z["start_s"] = z.context_start_s + 2 * t
                    z["end_s"] = z.start_s + 2
                    z["branch"] = BRANCH[b]
                    z["seed"] = seed
                    z["version"] = "typed_span_expanded/20261127_v2"
                    z["word"] = ids[:, b].ravel()
                    z["family"] = maps[b][z.word]
                    z["rms"] = self.attr[m][..., 0].ravel()
                    z["units"] = (
                        "uV"
                        if m == 0
                        else np.where(z.dataset.eq("simultaneous_eeg_nirs"), "uM", "relative_Hb")
                    )
                    z["alpha_uV2"] = self.attr[m][..., 1].ravel() if m == 0 else np.nan
                    z["peak_hz"] = self.attr[m][..., 2].ravel() if m == 0 else np.nan
                    z["hbo_slope"] = self.attr[m][..., 1].ravel() if m == 1 else np.nan
                    z["hbr_slope"] = self.attr[m][..., 2].ravel() if m == 1 else np.nan
                    z["sum_decode_rmse"] = self.err[m].ravel() if seed == 17 else np.nan
                    z.to_csv(fh, index=False, header=b == 0, float_format="%.8g")
