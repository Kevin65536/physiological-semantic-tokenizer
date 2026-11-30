"""Population views complementing the illustrated IDs, sites and events."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from export_span_atlas import BRANCH
from span_atlas_views import PATH, TASK, fig, matrix, native_mean
from span_atlas_space import by_person, head
from span_atlas_sequences import disjoint
from src.analysis.span_atlas import aligned_slices, person_interval, runs


def population(d, page, pop, out):
    f, ax = fig(2, 4)
    tables = []
    for ds, m in pop.panels:
        row = {("eeg_fnirs_single_trial", 0): 0, ("simultaneous_eeg_nirs", 1): 1}.get((ds, m))
        p = pop.panels[ds, m]
        for b in range(2):
            # O and S use their own frozen vocabularies.
            family = p["family"] if b == 0 else np.full_like(p["family"], -1)
            if b:
                for i, e in enumerate(p["events"]):
                    with np.load(d.folder / f"native_{e}_{m}.npz") as v:
                        index = [p["names"].index(k) for k in v["names"]]
                        family[i, index] = np.where(
                            v["valid"], d.maps[m * 2 + 1][v["ids"][1]].astype(np.int16), -1
                        )
            for fam in range(8):
                arr = by_person(p, family == fam, p["valid"])
                for ix, who in enumerate(np.unique(p["people"])):
                    sel = p["people"] == who
                    den = p["valid"][sel].sum((0, 2))
                    for j, name in enumerate(p["names"]):
                        tables.append((ds, m, b, fam, who, name, int(den[j]) * 2, arr[ix, j]))
                if row is not None and b == 0 and fam % 2 == 0:
                    head(
                        ax[4 * row + fam // 2],
                        p["xy"],
                        native_mean(arr),
                        f"{BRANCH[2*m]} · 族 {fam}",
                        vmin=0,
                        vmax=1,
                    )
    tab = pd.DataFrame(
        tables,
        columns=["dataset", "modality", "component", "family", "person", "sensor", "valid_s", "occupancy"],
    )
    tab.to_csv(out / "native_family_occupancy.csv.gz", index=False)
    check = (
        tab[tab.valid_s > 0].groupby(["dataset", "modality", "component", "person", "sensor"]).occupancy.sum()
    )
    np.testing.assert_allclose(check, 1)
    page(
        "spatial_population",
        "所有训练词族的逐人空间覆盖",
        "图中选取偶数族展示两套布局。配套表覆盖两数据集、四分支的全部八族，包括每个人每个原生位置的有效观测秒数与零占用。",
        f,
        "顶视图用同一比例色标。每人先将命中秒数除以有效秒数，再按人等权；同位置同一人的八族占用之和已逐项核验为一。不同布局保持原生通道名。",
        "native_family_occupancy.csv.gz · 全部原生通道",
    )
    dwell = []
    for task in TASK:
        for b in range(4):
            es = disjoint(d.meta, np.flatnonzero(d.dev & d.meta.task.eq(task)), b // 2)
            for site in range(4):
                for ev in es:
                    for level, array in (("family", d.fam), ("word", d.ids)):
                        prev = {}
                        for word, l, r in runs(array[ev, b, site]):
                            dwell.append(
                                (
                                    task,
                                    d.people[ev],
                                    ev,
                                    b,
                                    site,
                                    level,
                                    int(word),
                                    l,
                                    2 * (r - l),
                                    l == 0,
                                    r == 15,
                                    2 * (l - prev[word]) if word in prev else np.nan,
                                )
                            )
                            prev[word] = r
    tab = pd.DataFrame(
        dwell,
        columns=[
            "task",
            "subject",
            "event",
            "branch",
            "site",
            "level",
            "code",
            "start_slot",
            "duration_s",
            "left_censored",
            "right_censored",
            "return_gap_s",
        ],
    )
    tab.to_csv(out / "bouts.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    # Each point is one person/family summary, including censored support in the table.
    f, ax = fig(2, 2)
    for b, a in enumerate(ax):
        g = tab[(tab.branch == b) & (tab.level == "family") & ~tab.left_censored & ~tab.right_censored]
        by = g.groupby(["subject", "code"]).duration_s.mean().unstack()
        for who, row in by.iterrows():
            a.plot(row.index, row, ".-", alpha=0.55)
        a.set(xlabel="词族", ylabel="人内完整驻留均值 (s)", title=BRANCH[b], xticks=range(8))
    page(
        "dwell_population",
        "四分支各词族的驻留分布",
        f"去重开发面板记下 {len(tab):,} 个精确词或词族驻留段，各段均保留时间、截断方向、回访间隔及原事件。",
        f,
        "每条线连接同一人的八个词族，空位为该人没有完整驻留。按模态本地时钟去除重叠窗口，保留原生位置，窗末或窗首被截断的段不计入图中均值。",
        "bouts.csv.gz · 全四任务、四配对位置、种子 17",
    )
    pairrows = []
    meta = d.meta
    for task in TASK:
        dev = np.flatnonzero(d.dev & meta.task.eq(task) & (meta.donor >= 0))
        for b in range(4):
            site = int(d.selected.query("task==@task and path==@b").iloc[0].site)
            for who in sorted(set(d.people[dev])):
                ev = dev[d.people[dev] == who]
                donor = meta.donor.to_numpy()[ev]
                for lag in range(-14, 15):
                    sl, sr = aligned_slices(15, lag)
                    target = d.fam[ev, 2 + b % 2, site, sr]
                    for key, src in (("observed", ev), ("mismatched", donor)):
                        pair = 8 * d.fam[src, b // 2, site, sl] + target
                        mat = np.bincount(pair.ravel(), minlength=64)
                        pairrows.extend(
                            (task, b, site, who, 2 * lag, key, j // 8, j % 8, int(n), pair.size)
                            for j, n in enumerate(mat)
                        )
    tab = pd.DataFrame(
        pairrows,
        columns=[
            "task",
            "path",
            "site",
            "person",
            "hb_minus_eeg_s",
            "pairing",
            "eeg_family",
            "hb_family",
            "count",
            "opportunities",
        ],
    )
    tab.to_csv(out / "family_lags.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})
    z = tab[tab.task == "mental_arithmetic"].copy()
    z["rate"] = z["count"] / z.opportunities
    f, ax = fig(2, 2)
    for b, a in enumerate(ax):
        sel = d.selected.query("task=='mental_arithmetic' and path==@b").iloc[0]
        from src.analysis.typed_span_patterns import pattern_fields

        e, _, h, _ = pattern_fields(sel.word)
        g = (
            z[(z.path == b) & (z.eeg_family == e) & (z.hb_family == h)]
            .groupby(["pairing", "hb_minus_eeg_s"])
            .rate.mean()
        )
        for control, style in (("observed", "-"), ("mismatched", "--")):
            series = g.loc[control]
            a.plot(series.index, series, style, label=("同步", "块错配")[control == "mismatched"])
        a.legend(fontsize=7)
        a.set(title=f"{PATH[b]} · 起始族 {e}/{h}", xlabel="Hb 减 EEG (s)", ylabel="人均联合占用")
    page(
        "lag_population",
        "保留模态内结构的块错配控制",
        "四条曲线比较心算训练候选的起始族。每一条真实配对和错配曲线有相同机会数，其差可定位到具体的人、位置和时差。",
        f,
        "对照沿用固定 donor：同人、同记录、同任务条件且时间不重叠；Hb 固定，换整段 EEG，保留段内词序。附表覆盖四任务、四路径、全部族对与 −28 至 +28 秒，含零命中。",
        "family_lags.csv.gz · 固定 donor 与有效机会数",
    )


def phenotype(d, page, out):
    f, ax = fig(2, 4)
    rows = []
    for b in range(4):
        m = b // 2
        tr = d.tr
        dv = d.dv
        a = d.ids[tr, b, 0].ravel()
        top = np.argsort(-np.bincount(a, minlength=len(d.maps[b])), kind="stable")[:24]
        vec = d.books[str(b)][top]
        dist = pdist(vec)
        cuts = np.quantile(dist, [0.2, 0.4, 0.6, 0.8])
        bin_id = np.digitize(dist, cuts)
        vals = []
        for who in np.unique(d.people[dv]):
            es = dv[d.people[dv] == who]
            code = d.ids[es, b, 0].ravel()
            obs = d.attr[m][es, 0].reshape(-1, 3)
            means = np.array(
                [obs[code == word].mean(0) if np.any(code == word) else [np.nan] * 3 for word in top]
            )
            for j, label in enumerate((("RMS", "alpha", "peak_hz"), ("RMS", "HbO_slope", "HbR_slope"))[m]):
                delta = pdist(means[:, j, None])
                ok = np.isfinite(delta)
                for k in range(5):
                    v = delta[(bin_id == k) & ok]
                    rows.append((b, who, label, k + 1, len(v), v.mean() if len(v) else np.nan))
            vals.append(means)
        h = native_mean(vals)
        scale = d.attr[m][tr, 0, :, 1:].reshape(-1, 2).std(0)
        matrix(
            ax[b],
            squareform(pdist(h[:, 1:] / np.maximum(scale, 1e-12))),
            BRANCH[b] + " · 实测属性距离",
            "训练频次词序",
            "训练频次词序",
        )
        g = pd.DataFrame(rows, columns=["branch", "person", "attribute", "bin", "pairs", "difference"])
        label = "alpha" if m == 0 else "HbO_slope"
        p = g[(g.branch == b) & (g.attribute == label)].pivot(
            index="person", columns="bin", values="difference"
        )
        for _, row in p.iterrows():
            ax[4 + b].plot(p.columns, row, alpha=0.45)
        lo, hi = person_interval(p.to_numpy())
        ax[4 + b].fill_between(p.columns, lo, hi, alpha=0.16)
        ax[4 + b].plot(p.columns, p.mean(), color="black")
        ax[4 + b].set(title=label, xlabel="原码距五分位", ylabel="属性差")
    pd.DataFrame(rows, columns=["branch", "person", "attribute", "bin", "pairs", "difference"]).to_csv(
        out / "neighbor_attributes.csv", index=False
    )
    page(
        "geometry_population",
        "两种模态和两个分支的多属性近邻",
        "按训练出现次数固定每分支的 24 个活跃词，同一心算位置在人内比较两个词的属性。每个距离分箱保留可配对词数。",
        f,
        "上排为实测属性间欧氏距离（EEG 取 α 功率与峰频，Hb 取两色斜率；各属性除以本位置训练标准差）。下排 EEG 读 α 功率差、Hb 读 HbO 斜率差，阴影按开发被试重采样。",
        "neighbor_attributes.csv · 四分支，每人每箱的原始单位属性差",
    )
    f, ax = fig(1, 2)
    for m, a in enumerate(ax):
        v = d.attr[m][d.tr, 0, :, 1].ravel()
        cut = np.quantile(v, [0.25, 0.5, 0.75])
        g = d.attr[m][d.dv, 0]
        family = np.digitize(g[..., 1], cut)
        for who in np.unique(d.people[d.dv]):
            sel = d.people[d.dv] == who
            yy = [
                g[sel, :, 2][family[sel] == i].mean() if np.any(family[sel] == i) else np.nan
                for i in range(4)
            ]
            a.plot(np.arange(4) + 1, yy, "o-", label=who)
        a.legend(fontsize=7)
        a.set(
            xlabel=("训练 α 功率四分位", "训练 HbO 斜率四分位")[m],
            ylabel=("实测峰频 (Hz)", "实测 HbR 斜率（相对 Hb/s）")[m],
            xticks=range(1, 5),
        )
    page(
        "attribute_families",
        "用独立实测属性描述词族",
        "将训练成员按绝对 α 功率或 HbO 斜率分为四档，冻结边界后，在开发人群读取未参与分档的峰频和 HbR 斜率。",
        f,
        "这两组属性分档与八个码向量词族并行。每条线属于同一名被试；纵轴属性没有参与设阈。心算 EEG 取 F3，Hb 取 AF3Fp1，两秒格按各自物理单位计算。",
        "发词表与训练实测属性分位数",
    )
