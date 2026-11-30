"""E–F. Native sensor denominators and clock-aligned EEG/Hb events."""

from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cdist
from matplotlib.collections import LineCollection

from span_atlas_views import BRANCH, COL, HB, PATH, T, fig, matrix, trace, stripes, native_mean
from span_atlas_sequences import disjoint
from src.analysis.span_atlas import aligned_slices, burst_envelope, recurrence, runs, slopes


def head(ax, xy, values, title, **kw):
    ok = np.isfinite(xy).all(-1) & np.isfinite(values)
    ax.set_aspect("equal")
    ax.set(title=title, xlabel="传感器顶视 x", ylabel="y")
    ax.scatter(*xy[np.isfinite(xy).all(-1)].T, color="#dddddd", s=10)
    im = ax.scatter(*xy[ok].T, c=values[ok], s=48, cmap=kw.pop("cmap", "viridis"), **kw)
    ax.figure.colorbar(im, ax=ax, shrink=0.66)
    return im


class NativePopulation:
    def __init__(self, d):
        self.events = disjoint(d.meta, np.flatnonzero(d.dev))
        self.panels = {}
        for m in range(2):
            for ds in d.meta.dataset.unique():
                events = np.intersect1d(
                    disjoint(d.meta, np.flatnonzero(d.dev), m), d.meta.index[d.meta.dataset.eq(ds)]
                )
                items = []
                for e in events:
                    with np.load(d.folder / f"native_{e}_{m}.npz") as z:
                        items.append(dict(z))
                # Join by native name; compare only measured coordinates on this montage.
                names = sorted(set(n for v in items for n in v["names"]))
                shape = (len(events), len(names), 15)
                arrays = dict(
                    code=np.full(shape, -1, int),
                    valid=np.zeros(shape, bool),
                    obs=np.full(shape + (3,), np.nan),
                    dec=np.full(shape + (3,), np.nan),
                    scale=np.full(shape[:2], np.nan),
                )
                xy = np.full((len(names), 2), np.nan)
                xyz = np.full((len(names), 3), np.nan)
                for j, v in enumerate(items):
                    order = [names.index(n) for n in v["names"]]
                    known = np.isfinite(xy[order]).all(-1) & np.isfinite(v["xy"]).all(-1)
                    if not np.allclose(xy[order][known], v["xy"][known], atol=1e-4):
                        raise ValueError("geometry varies inside montage")
                    xy[order] = v["xy"]
                    xyz[order] = v["xyz"]
                    arrays["scale"][j, order] = v["scale"]
                    arrays["valid"][j, order] = v["valid"]
                    arrays["code"][j, order] = v["ids"][0]
                    for k in ("obs", "dec"):
                        arrays[k][j, order] = np.where(v["valid"][..., None], v[k], np.nan)
                arrays.update(names=names, xy=xy, xyz=xyz, events=events, people=d.people[events])
                arrays["family"] = np.where(
                    arrays["valid"], d.maps[2 * m][arrays["code"]].astype(np.int16), -1
                )
                self.panels[ds, m] = arrays


def by_person(p, numerator, denominator):
    values = []
    for who in np.unique(p["people"]):
        sel = p["people"] == who
        n = numerator[sel].sum(axis=(0, 2))
        de = denominator[sel].sum(axis=(0, 2))
        values.append(np.divide(n, de, out=np.full(n.shape, np.nan), where=de > 0))
    return np.array(values)


def spatial(d, page, pop):
    ds = "eeg_fnirs_single_trial"
    p = pop.panels[ds, 1]
    family = d.focal
    valid = p["valid"]
    active = p["family"] == family
    occ = by_person(p, active, valid)
    support = np.sum(np.isfinite(occ) & (occ > 0), axis=0)
    dwell = defaultdict(list)
    for e, who in enumerate(p["people"]):
        for s, seq in enumerate(p["family"][e]):
            for w, l, r in runs(seq):
                if w == family and l > 0 and r < 15 and seq[l - 1] >= 0 and seq[r] >= 0:
                    dwell[who, s].append(2 * (r - l))
    duration = np.array(
        [
            (
                np.mean([np.mean(v) for (who, s), v in dwell.items() if s == j])
                if any(s == j for who, s in dwell)
                else np.nan
            )
            for j in range(len(support))
        ]
    )
    f, ax = fig(1, 3)
    for a, v, title in zip(
        ax,
        [native_mean(occ), duration, support],
        [f"Hb-S 族 {family} 占用比例", "完整驻留时长 (s)", "至少出现一次的人数"],
    ):
        head(a, p["xy"], v, title)
    page(
        "E1",
        "原生位置按有效时长归一的词族占用",
        f"Single-Trial 图包含 {len(p['names'])} 个原生 Hb 位置、{len(set(p['people']))} 人及 {len(p['events'])} 个 Hb 时钟互不重叠的事件窗。",
        f,
        "每个位置先在人内用命中秒数除以可用秒数，再对人等权。驻留排除窗端截断段；灰点无该统计量。所有空间图均在传感器坐标中绘制。",
        "全原生通道回放 · native_*_1.npz",
    )
    m = 0
    p = pop.panels[ds, m]
    take = np.flatnonzero(d.train & d.meta.dataset.eq(ds))
    ids = d.ids[take, 0].ravel()
    feat = (d.attr[0][take, ..., 0] / d.scale[take, 0, :, None]).ravel()
    n = np.bincount(ids, minlength=len(d.maps[0]))
    bank = np.divide(
        np.bincount(ids, weights=feat, minlength=len(n)), n, out=np.full(len(n), np.nan), where=n > 0
    )
    values = [p["obs"][..., 0], bank[p["code"]], p["dec"][..., 0]]
    pooled = []
    common = p["valid"] & np.isfinite(values[1])
    for v in values:
        val = np.where(common, v * p["scale"][..., None], 0)
        pooled.append(native_mean(by_person(p, val, common)))
    low = np.nanmin(pooled)
    high = np.nanmax(pooled)
    f, ax = fig(1, 3)
    for a, v, k in zip(ax, pooled, ["实测 RMS", "按发词查训练成员 RMS", "整数解码和 RMS"]):
        head(a, p["xy"], v, k + " (µV)", vmin=low, vmax=high)
    page(
        "E2",
        "同一属性在实测、词关联与解码空间中的分布",
        f"对 Single-Trial 原生 EEG 的 {common.sum():,} 个位置×两秒格作三方配对，占有效格的 {common.sum()/p['valid'].sum():.1%}。",
        f,
        "中图只在训练四位置有同一 EEG-S 精确词时可计算；训练归一化 RMS 再乘当前通道尺度。三图用相同有效交集、被试等权和 µV 色标。",
        "种子 17 · 全通道 EEG、四位置训练成员",
    )
    family = int(np.bincount(d.fam[d.tr, 0, 0].ravel()).argmax())
    active = p["family"] == family
    rates = []
    sups = []
    for who in np.unique(p["people"]):
        sel = p["people"] == who
        a = active[sel].transpose(1, 0, 2).reshape(len(p["names"]), -1).astype(float)
        v = p["valid"][sel].transpose(1, 0, 2).reshape(len(p["names"]), -1).astype(float)
        count = a @ a.T
        den = v @ v.T
        rates.append(np.divide(count, den, out=np.full(count.shape, np.nan), where=den > 0))
        sups.append(count > 0)
    rate = native_mean(rates)
    sup = np.sum(sups, 0)
    xyz = p["xyz"]
    dist = cdist(xyz, xyz)
    f, ax = fig(1, 2)
    geom = np.where(np.isfinite(dist), dist, np.inf)
    ij = set()
    for i in range(len(dist)):
        for j in np.argsort(geom[i])[:4]:
            if i != j and geom[i, j] <= 0.75:
                ij.add(tuple(sorted((i, j))))
    for i, j in ij:
        ax[0].plot(*p["xy"][[i, j]].T, color=".8", lw=0.65)
    pairs = [
        (i, j) for i, j in zip(*np.triu_indices(len(dist), 1)) if np.isfinite(dist[i, j]) and rate[i, j] > 0
    ]
    top = sorted(pairs, key=lambda k: -rate[k])[:8]
    for i, j in top:
        ax[0].plot(*p["xy"][[i, j]].T, color=COL[1], lw=1 + 0.5 * sup[i, j])
    ax[0].scatter(*p["xy"].T, s=10, color=COL[0])
    ax[0].set(aspect="equal", title="灰线为允许邻域，橙线为实测共现最高八边")
    matrix(ax[1], rate, "共同占用／双方有效时间", "原生通道序号", "原生通道序号")
    i, j = top[0]
    ex = np.argwhere(active[:, i] & active[:, j])[0]
    page(
        "E3",
        "头皮共现网络和模型邻域",
        f"族 {family} 共现最高的一对为 {p['names'][i]} 与 {p['names'][j]}：占有效同步时间 {rate[i,j]:.1%}，{sup[i,j]} 人支持，单位球弦距 {dist[i,j]:.2f}。",
        f,
        f"橙线线宽随人数增大。一个可回查实例为事件行 {p['events'][ex[0]]}、格 {ex[1]}；分母先按人计算。允许邻域按模型四近邻与 0.75 弦距确定。",
        "全通道 EEG 有效格、训练词族和原生坐标",
    )
    ev = d.e
    v = dict(np.load(d.folder / f"native_{ev}_1.npz"))
    fam = d.maps[2][v["ids"][0]]
    start = int(d.ex.hb_slot)
    f, ax = fig(2, 3)
    for k, a in enumerate(ax[:5]):
        slot = min(max(start - 2, 0) + k, 14)
        head(
            a,
            v["xy"],
            np.where(v["valid"][:, slot], fam[:, slot] == d.focal, np.nan),
            f"事件 {T[slot]:+} s",
            vmin=0,
            vmax=1,
        )
    matrix(
        ax[5],
        np.where(v["valid"], fam == d.focal, np.nan),
        f"Hb-S 族 {d.focal} 是否出现",
        "两秒格",
        "原生通道",
        vmin=0,
        vmax=1,
    )
    page(
        "E4",
        "同一候选事件的时空招募顺序",
        f"围绕候选 Hb 首格（事件相对 {T[start]:+} 秒）观察 Hb-S 族 {d.focal} 在原生位置的出现。每幅头图间隔两秒。",
        f,
        "黄色表示该位置命中，紫色为可用但未命中，灰点为缺失。右下每行是一个实测通道，时间向右；单个事件只用于回放。",
        d.meta.id[ev],
    )
    f, ax = fig(2, 2)
    for col, site in enumerate((0, 1)):
        h = d.wave(1, e=ev, site=site).reshape(-1, 2)
        trace(
            ax[col],
            h,
            10,
            ["HbO", "HbR"],
            HB,
            start=-5,
            title=("左 AF3Fp1", "右 AF4Fp2")[col],
            unit="相对 Hb",
        )
        s = d.wave(1, "S", ev, site).reshape(-1, 2)
        o = d.wave(1, "O", ev, site).reshape(-1, 2)
        trace(
            ax[col + 2],
            np.c_[s[:, 0], o[:, 0]],
            10,
            ["S", "O"],
            start=-5,
            title="对应 HbO 整数解码分量",
            unit="相对 Hb",
        )
        inset = ax[col].inset_axes([0, -0.01, 1, 0.10])
        inset.imshow(d.fam[ev, 2:, site], aspect="auto", vmin=0, vmax=9, cmap="tab10")
        inset.set_axis_off()
    page(
        "E5",
        "左右位置的实测轨迹、词族与分量组成",
        "同一心算事件的左右额部位置对齐到各自 Hb 标记。下排给各自的 HbO 两路整数解码，使幅度变化可回到分支。",
        f,
        "上排小色带从上至下是 Hb-S、Hb-O，各色对应训练定义的八族；暖色实线为 HbO，蓝色虚线为 HbR。左右通道有各自的位置训练尺度，已还原到相对 Hb。",
        d.meta.id[ev],
    )
    f, ax = fig(2, 6)
    for row, (ds, label) in enumerate((("eeg_fnirs_single_trial", "ST"), ("simultaneous_eeg_nirs", "SIM"))):
        p = pop.panels[ds, 1]
        occ = by_person(p, p["family"] == d.focal, p["valid"])
        for j, who in enumerate(np.unique(p["people"])):
            head(ax[6 * row + j], p["xy"], occ[j], f"{label} {who}", vmin=0, vmax=1)
        for j in range(len(occ), 5):
            ax[6 * row + j].axis("off")
        head(ax[6 * row + 5], p["xy"], native_mean(occ), label + " 人均", vmin=0, vmax=1)
    page(
        "E6",
        "两套原生布局中的个人占用图与群体共识",
        "上排为 Single-Trial 四人，下排为 Simultaneous 五人。两套布局各自保持原始测量位置，同色对应相同占用比例。",
        f,
        "每人按所有有效时长计算同一 Hb-S 族占用。最后一列对该数据集有观测的人等权；未覆盖区域保持空白，跨数据集仅作有测量位置的布局对照。",
        "两数据集原生通道布局与去重窗口",
    )


def trigger(code):
    pairs = (8 * code[:, :-1] + code[:, 1:]).ravel()
    counts = np.bincount(pairs, minlength=64)
    counts[np.arange(8) * 9] = 0
    return divmod(int(counts.argmax()), 8)


def hits(code, pair):
    return np.argwhere((code[:, :-1] == pair[0]) & (code[:, 1:] == pair[1])) + np.array([0, 1])


def coupling(d, page, pop):
    es = disjoint(d.meta, d.dv)
    tr = disjoint(d.meta, d.tr)
    f, ax = fig(2, 4)
    for path in range(4):
        a, b = path // 2, 2 + path % 2
        for row, lag in enumerate((0, 2)):
            sl, sr = aligned_slices(15, lag)
            u = d.fam[es, a, 0, sl]
            v = d.fam[es, b, 0, sr]
            mat = np.bincount((8 * u + v).ravel(), minlength=64).reshape(8, 8)
            matrix(
                ax[4 * row + path],
                mat / mat.sum(),
                f"{PATH[path]} · τ={lag*2} s",
                "Hb 族",
                "EEG 族",
                vmin=0,
                vmax=0.25,
            )
    page(
        "F1",
        "四条跨模态路径的词族共现矩阵",
        f"以心算 F3／AF3Fp1 为配对位置，零时差有 {len(es)*15} 个机会，Hb 晚 4 秒有 {len(es)*13} 个机会，来自 {len(set(d.people[es]))} 人。",
        f,
        "每格为该族对占所有有效对的比例；四列依次为 EEG-S→Hb-S、S→O、O→S、O→O。同页比较使用同一色标，τ 定义为 Hb 时间减 EEG 时间。",
        "去重开发窗口 · 四路径",
    )
    f, ax = fig(2, 2)
    centers = []
    for row, b in enumerate((0, 2)):
        pair = trigger(d.fam[tr, b, 0])
        found = hits(d.fam[es, b, 0], pair)
        full = [(es[j], k) for j, k in found if 2 <= k <= 12]
        centers.append(full)
        profiles = []
        stage = []
        for e, k in full:
            h = d.wave(1, e=e, site=0).reshape(-1, 2)[20 * (k - 2) : 20 * (k + 3)]
            env = burst_envelope(d.wave(0, e=e, site=0).ravel())[1][400 * (k - 2) : 400 * (k + 3)]
            profiles.append((d.people[e], h, env))
            stage.append(d.fam[e, 2, 0, k - 2 : k + 3])
        for who in sorted({v[0] for v in profiles}):
            if row == 0:
                val = np.mean([v[1] for v in profiles if v[0] == who], 0)
                for c in range(2):
                    ax[0].plot(np.arange(100) / 10 - 4, val[:, c], color=HB[c], ls=("-", "--")[c], alpha=0.6)
            else:
                val = np.mean([v[2] for v in profiles if v[0] == who], 0)
                ax[2].plot(np.arange(2000) / 200 - 4, val, label=who)
        ax[2 * row].axvline(0, ls=":", color=".4")
        ax[2 * row].set(
            title=f"{BRANCH[b]} 族 {pair[0]}→{pair[1]} · {len(full)} 次",
            xlabel="相对换族时间 (s)",
            ylabel=("HbO 实线／HbR 虚线（相对 Hb）", "α 包络 (µV)")[row],
        )
        matrix(
            ax[2 * row + 1],
            np.mean(np.eye(8)[np.array(stage)], axis=0).T,
            "真实 Hb-S 词族组成",
            "相对两秒格（0 对应第 3 列）",
            "词族",
        )
    page(
        "F2",
        "EEG 触发的真实 Hb 响应与反向回放",
        "按训练中最频繁的换族对固定触发定义。开发窗口内保留前后各两格均有实测支持的出现，分别汇总至被试。",
        f,
        "上排由 EEG-S 触发双颜色轨迹；下排由 Hb-S 触发 EEG α 包络。零线是第二个词起点。右图给触发附近的 Hb-S 占用，边缘事件从相应分母排除。",
        "心算 F3／AF3Fp1 · 训练定义、开发回放",
    )
    members = d.members.query("task==@d.ex.task and path==@d.ex.path").groupby("subject").head(1).head(4)
    f, ax = fig(len(members), 2)
    for j, r in enumerate(members.itertuples()):
        stripes(
            ax[2 * j],
            d.fam[r.event_index, :, r.site],
            f"{r.subject} · EEG {T[r.eeg_slot]:+} s → Hb {T[r.hb_slot]:+} s",
        )
        h = d.wave(1, e=r.event_index, site=r.site).reshape(-1, 2)
        trace(ax[2 * j + 1], h, 10, ["HbO", "HbR"], HB, start=-5, unit="相对 Hb")
        env = burst_envelope(d.wave(0, e=r.event_index, site=r.site).ravel())[1]
        twin = ax[2 * j + 1].twinx()
        twin.plot(-5 + np.arange(len(env)) / 200, env, color=COL[0], alpha=0.35, lw=0.5)
        twin.set_ylabel("EEG α (µV)")
    page(
        "F3",
        "同一跨模态候选在不同被试中的真实回放",
        f"训练选定的心算 SS 候选有 {len(members)} 位开发被试可展示首个真实成员。每行独立保留其词序和两种测量。",
        f,
        "左侧格中数字为四分支词族，标题给候选的两路起点。右侧红蓝轨迹为 Hb 双颜色，绿色为 EEG 包络。最终筛选为 0/16 通过双种子，单例用于解释。",
        "selected.csv、members.csv、对应实测窗口",
    )
    f, ax = fig(2, 2)
    pair0 = trigger(d.fam[tr, 0, 0])
    pair1 = trigger(d.fam[tr, 2, 0])
    lags = np.arange(-14, 15)
    op = []
    matched = []
    measured = []
    coded = []
    who = []
    for lag in lags:
        sl, sr = aligned_slices(15, int(lag))
        u = d.fam[es, 0, 0, sl]
        v = d.fam[es, 2, 0, sr]
        op.append(u.size)
        matched.append(np.mean((u == pair0[1]) & (v == pair1[1])))
    ax[0].plot(2 * lags, matched)
    ax[0].set(ylabel="两目标族同现比例", xlabel="Hb 减 EEG 时差 (s)")
    ax[1].bar(2 * lags, op)
    ax[1].set(ylabel="有效机会数", xlabel="时差 (s)")
    for ev in es:
        e = hits(d.fam[ev : ev + 1, 0, 0], pair0)
        h = hits(d.fam[ev : ev + 1, 2, 0], pair1)
        if not len(h) or not len(e):
            continue
        env = burst_envelope(d.wave(0, e=ev, site=0).ravel())[1]
        hb = d.wave(1, e=ev, site=0).reshape(-1, 2)[:, 0]
        for _, k in e:
            hslot = h[np.argmin(abs(h[:, 1] - k)), 1]
            et = k * 2 + np.argmax(np.abs(np.diff(env[k * 400 : (k + 1) * 400]))) / 200
            ht = hslot * 2 + np.argmax(np.abs(np.diff(hb[hslot * 20 : (hslot + 1) * 20]))) / 10
            coded.append(2 * (hslot - k))
            measured.append(ht - et)
            who.append(d.people[ev])
    for a, values, lab in zip(ax[2:], (coded, measured), ("两秒编码锚点", "格内最大绝对变化率")):
        for p in sorted(set(who)):
            v = np.array(values)[np.array(who) == p]
            a.plot(np.sort(v), np.arange(1, len(v) + 1) / len(v), label=p)
        a.legend(fontsize=7)
        a.axvline(0, ls=":", color=".5")
        a.set(title=lab, xlabel="Hb 减 EEG (s)", ylabel="人内累计比例")
    page(
        "F4",
        "编码时间与实测变化点上的双向时滞",
        f"对每次 EEG 换族配同窗最近的目标 Hb 换族，得到 {len(coded)} 对；编码锚点与实测定位的时差中位数分别为 {np.median(coded):.1f}、{np.median(measured):.1f} 秒。",
        f,
        "上排扫描 −28 至 +28 秒，保留逐时差机会数。下排在目标两秒内分别用 EEG α 包络和 HbO 最大绝对一阶变化定位，双向显示；描述量受 30 秒上下文影响。",
        "心算开发集 · 两种时钟定位",
    )
    f, ax = fig(1, 3)
    scatter = []
    waves = []
    for ev in es:
        w = d.wave(0, e=ev, site=0).ravel()
        env = burst_envelope(w)[1]
        i = np.argmax(env)
        k = min(i // 400, 14)
        seq = env > np.percentile(env, 75)
        duration = next((r - l) / 200 for on, l, r in runs(seq) if on and l <= i < r)
        h = d.wave(1, e=ev, site=0)[k]
        ss = slopes(h)
        scatter.append([env[i], duration, *ss])
        waves.append(h.reshape(-1, 2))
    z = np.array(scatter)
    for c in range(2):
        im = ax[c].scatter(z[:, 0], z[:, 2 + c], c=z[:, 1], s=13, cmap="viridis")
        f.colorbar(im, ax=ax[c], label="突发时长 (s)")
        ax[c].set(xlabel="α 包络峰 (µV)", ylabel=("HbO", "HbR")[c] + " 斜率（相对 Hb/s）")
    for pick, color, lab in (
        (z[:, 0] <= np.quantile(z[:, 0], 0.25), COL[0], "低四分位"),
        (z[:, 0] >= np.quantile(z[:, 0], 0.75), COL[1], "高四分位"),
    ):
        for c in range(2):
            ax[2].plot(
                np.arange(20) / 10,
                np.mean(np.array(waves)[pick, :, c], 0),
                color=color,
                ls=("-", "--")[c],
                label=lab + (" HbO", " HbR")[c],
            )
    ax[2].legend(fontsize=7)
    ax[2].set(xlabel="同一格时间 (s)", ylabel="相对 Hb")
    page(
        "F5",
        "EEG 事件强度和持续时间对应怎样的 Hb 形态",
        f"每个去重心算窗口只选一次最大 α 包络，共 {len(z)} 个事件。与其同步的 HbO 斜率中位数为 {np.median(z[:,2]):.3g} 相对 Hb/s。",
        f,
        "每点是一个实测事件，颜色为包络超过该窗口 P75 的连续时长。旁图按峰值的上下四分位画两色均值；同一被试可贡献多个事件。",
        "心算 F3／AF3Fp1 · 事件内最强 α 突发",
    )
    spatial_lag(d, page)
    e = d.e
    s = d.site
    af = d.attr[0][e, s, :, 0:2]
    hf = d.attr[1][e, s, :, 1:]
    re = recurrence((af - af.mean(0)) / np.maximum(af.std(0), 1e-8))
    rh = recurrence((hf - hf.mean(0)) / np.maximum(hf.std(0), 1e-8))
    f, ax = fig(1, 3)
    for a, x, k in zip(ax, [re, rh], ["EEG RMS 与 α", "Hb 双斜率"]):
        matrix(a, x, k + " · RMS 距离", "两秒格", "两秒格")
    vals = []
    off = ~np.eye(15, dtype=bool)
    te = np.quantile(re[off], 0.25)
    th = np.quantile(rh[off], 0.25)
    for lag in range(-6, 7):
        l, r = aligned_slices(15, lag)
        x = re[l, l]
        y = rh[r, r]
        mask = ~np.eye(len(x), dtype=bool)
        vals.append(((x <= te) & (y <= th))[mask].mean())
    ax[2].plot(np.arange(-6, 7) * 2, vals, "o-")
    ax[2].set(xlabel="Hb 减 EEG (s)", ylabel="共同复现的非对角格比例")
    page(
        "F7",
        "不同时间偏移下的双模态联合复现",
        f"代表窗口零偏移时的共同复现率为 {vals[6]:.1%}，比较范围为 ±12 秒。",
        f,
        "每个模态先在窗口内按属性标准化，构建所有两秒格间的距离；低于其非对角距离 P25 定义复现。延迟 Hb 子矩阵与相同长度 EEG 子矩阵相交，分母仅含双方支持的非对角格。",
        d.meta.id[e],
    )
    f, ax = fig(2, 2)
    stripes(ax[0], d.fam[e, :, s])
    for m, a in enumerate(ax[1:3]):
        x = d.wave(m, e=e, site=s).reshape(-1, 1 + m)[:, 0]
        S = d.wave(m, "S", e, s).reshape(-1, 1 + m)[:, 0]
        O = d.wave(m, "O", e, s).reshape(-1, 1 + m)[:, 0]
        trace(
            a,
            np.c_[x, S, O],
            (200, 10)[m],
            ["X", "解码 S", "解码 O"],
            start=-5,
            title=("EEG", "HbO")[m],
            unit=("µV", "相对 Hb")[m],
        )
    v = np.load(d.folder / f"native_{e}_1.npz")
    k = int(d.ex.hb_slot)
    head(
        ax[3],
        v["xy"],
        np.where(v["valid"][:, k], d.maps[2][v["ids"][0, :, k]], np.nan),
        f"Hb 候选起点 {T[k]:+} s · 族号",
        vmin=0,
        vmax=7,
    )
    page(
        "F8",
        "同一真实片段中的四流共同演变",
        "同一开发成员的离散轨迹、EEG 与 HbO 解码组成，以及 Hb 候选起点的传感器分布在此对齐。",
        f,
        "解码取成对的完整整数序列。S/O 由本模型合成，在事件面板没有同步教师目标；双颜色实测见 F3。空间颜色表示词族编号。",
        d.meta.id[e],
    )


def spatial_lag(d, page):
    events = disjoint(d.meta, d.dv)
    # Latency of each native sensor's strongest alpha / absolute HbO slope.
    blocks = []
    people = []
    names = None
    xy = None
    for ev in events:
        a, b = [dict(np.load(d.folder / f"native_{ev}_{m}.npz")) for m in range(2)]
        now = [list(v["names"]) for v in (a, b)]
        if names is None:
            names = now
            xy = [v["xy"] for v in (a, b)]
        if now != names:
            raise ValueError("event montage changed")
        peaks = []
        for v in (a, b):
            feat = np.abs(v["obs"][..., 1])
            ok = v["valid"].all(1)
            peaks.append(np.where(ok, feat.argmax(1), np.nan))
        blocks.append(2 * (peaks[1][None, :] - peaks[0][:, None]))
        people.append(d.people[ev])
    bl = np.array(blocks)
    people = np.array(people)
    with np.errstate(invalid="ignore"):
        human = np.array([native_mean(bl[people == p]) for p in np.unique(people)])
    lag = native_mean(human)
    support = np.isfinite(human).sum(0)
    from src.foundation.all_channel_span import neighbors
    import torch

    a, b = [np.load(d.folder / f"native_{events[0]}_{m}.npz") for m in (0, 1)]
    idx, ok = neighbors(torch.tensor(a["xyz"])[None], torch.tensor(b["xyz"])[None], 1, 0.75)
    edges = [
        (i, int(j))
        for i, (j, good) in enumerate(zip(idx[0, :, 0], ok[0, :, 0]))
        if good and np.isfinite(lag[i, int(j)])
    ]
    f, ax = fig(1, 2)
    lines = LineCollection(
        [[xy[0][i], xy[1][j]] for i, j in edges],
        cmap="coolwarm",
        linewidths=[0.7 + 0.7 * support[i, j] for i, j in edges],
    )
    vals = np.array([lag[i, j] for i, j in edges])
    bound = max(np.abs(vals).max(), 1)
    lines.set_array(vals)
    lines.set_clim(-bound, bound)
    ax[0].add_collection(lines)
    for k, mark in enumerate(("o", "^")):
        ax[0].scatter(*xy[k].T, s=15, marker=mark, label=("EEG", "Hb")[k])
    ax[0].legend()
    ax[0].set_aspect("equal")
    f.colorbar(lines, ax=ax[0], label="Hb 减 EEG (s)")
    i, j = edges[0]
    ev = next(e for k, e in enumerate(events) if np.isfinite(bl[k, i, j]))
    a, b = [np.load(d.folder / f"native_{ev}_{m}.npz") for m in (0, 1)]
    ax[1].plot(T, a["obs"][i, :, 1] * a["scale"][i] ** 2, "o-", label="α")
    ax[1].set(xlabel="相对事件时间 (s)", ylabel="绝对 α (µV²)")
    twin = ax[1].twinx()
    twin.plot(T, np.abs(b["obs"][j, :, 1]) * b["scale"][j], "s--", color=COL[1])
    twin.set_ylabel("|HbO 斜率|（相对 Hb/s）")
    page(
        "F6",
        "传感器配对的空间位置和事件内时差",
        f"显示 {len(edges)} 对有坐标且弦距不超过 0.75 的最近原生位置；右图回放 {names[0][i]} 与 {names[1][j]} 的一个共同有效窗口。",
        f,
        "在同窗比较绝对 α 功率最大格与绝对 HbO 斜率最大格；每人先对完整窗口平均，边色为人均时间差，线宽为支持人数。机会限于两端全部十五格均有效。",
        d.meta.id[ev],
    )
