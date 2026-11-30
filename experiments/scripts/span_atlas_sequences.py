"""Natural component pairs, temporally censored bouts and frozen motifs."""

from collections import Counter
import numpy as np
import pandas as pd
from scipy import signal

from span_atlas_views import BRANCH, COL, HB, T, fig, matrix, trace, stripes
from src.analysis.span_atlas import recurrence, runs, slopes, spectrum


def components(d, page):
    f, ax = fig(1, 3)
    e = d.dv
    s, o = d.fam[e, 0, 0].ravel(), d.fam[e, 1, 0].ravel()
    keys = (8 * s + o).astype(int)
    people = np.repeat(d.people[e], 15)
    freq = np.bincount(keys, minlength=64)
    sup = np.array([len(set(people[keys == i])) for i in range(64)])
    attr = d.attr[0][e, 0, :, 1].ravel()
    means = [
        (
            np.mean([attr[(keys == i) & (people == p)].mean() for p in set(people[keys == i])])
            if freq[i]
            else np.nan
        )
        for i in range(64)
    ]
    for a, x, label in zip(ax, [freq, sup, means], ["片段次数", "支持人数", "人均 α 功率 (µV²)"]):
        matrix(a, np.array(x).reshape(8, 8), label, "EEG-O 词族", "EEG-S 词族")
    page(
        "C1",
        "自然配对的支持和实测表型",
        f"心算开发集 F3 的 {len(keys)} 次自然配对覆盖 64 个可能族对中的 {sum(freq>0)} 个；{sum(sup>=2)} 个族对至少见于两人。",
        f,
        "每格的三幅读数对应相同 S/O 组合。次数按两秒片段计，人数按独立被试去重；人均 α 功率先在同一人内平均。",
        "心算开发集事件、四流发词、实测频谱",
    )
    f, ax = fig(1, 2)
    for b, a in enumerate(ax):
        fixed = np.bincount(d.fam[d.tr, b, 0].ravel()).argmax()
        keep = (s, o)[b] == fixed
        partner = (o, s)[b]
        for j, p in enumerate(sorted(set(people))):
            vals = [
                (
                    np.median(attr[keep & (partner == i) & (people == p)])
                    if np.any(keep & (partner == i) & (people == p))
                    else np.nan
                )
                for i in range(8)
            ]
            a.plot(np.arange(8), vals, marker="o", label=p)
        a.set(
            title=f"固定 {BRANCH[b]} 族 {fixed}",
            xlabel=f"{BRANCH[1-b]} 搭档词族",
            ylabel="实测 α 功率人内中位数 (µV²)",
            xticks=range(8),
        )
        a.legend(fontsize=8)
    page(
        "C2",
        "固定 S 或 O 后比较不同搭档",
        "固定本分支训练集中最常见的词族，交换另一个分支作为分组维度。每条线追踪同一名开发被试。",
        f,
        "仅采用自然出现的成员。横坐标为搭档的离散类别，折线用于辨认同一人；空白是该人没有这个组合。C1 给出每格支持，差异也可能包含事件组成。",
        "心算 F3 · 与 C1 同一批成员",
    )
    anchor = d.anchors.query("mod==0").iloc[0]
    z = dict(np.load(d.folder / anchor.file))
    s, o, x = [z[k][0].ravel() for k in ("s", "o", "x")]
    f, ax = fig(2, 2)
    trace(ax[0], np.c_[x, s, o], 200, ["X", "S", "O"], unit="训练尺度", title="实测、教师拟合和残差")
    for y, k in zip((s, o, x), ("S", "O", "X")):
        hz, p = signal.welch(y, fs=200, nperseg=400)
        ax[1].semilogy(hz, p, label=k)
    ax[1].set(xlim=(1, 45), xlabel="Hz", ylabel="尺度²/Hz", title="Welch 谱")
    ax[1].legend()
    for y, k in zip((s * s, o * o, 2 * s * o, x * x), ("S²", "O²", "2SO", "X²")):
        ax[2].plot(np.arange(15) * 2 + 1, y.reshape(15, -1).mean(1), label=k)
    ax[2].axhline(0, lw=0.5)
    ax[2].legend()
    ax[2].set(xlabel="锚点内时间 (s)", ylabel="均方 / 交叉项")
    hz, c = signal.csd(s, o, fs=200, nperseg=400)
    ax[3].plot(hz, 2 * c.real)
    ax[3].axhline(0, lw=0.6)
    ax[3].set(xlim=(1, 45), xlabel="频率 (Hz)", ylabel="交叉谱实部的两倍")
    ratio = np.mean(2 * s * o) / np.mean(x * x)
    page(
        "C3",
        "增强、抵消与能量交叉项",
        f"同一教师锚点上，交叉项 2⟨S,O⟩／⟨X,X⟩ 为 {ratio:+.2%}。上排可对照完整波形和各分量谱。",
        f,
        "左下逐个两秒格计算均方与有符号交叉项，三项相加复现 X 的均方。右下用相同 Hann 段求交叉谱；正值表示该频率增强，负值表示抵消。",
        anchor.parent,
    )
    f, ax = fig(1, 3)
    for a, (m, attr, label) in zip(ax, [(0, 0, "EEG α 功率"), (1, 0, "HbO 斜率"), (1, 1, "HbR 斜率")]):
        zlist = [(r, dict(np.load(d.folder / r.file))) for r in d.anchors.query("mod==@m").itertuples()]
        for curve, (k, word) in enumerate(zip(("x", "s", "o"), ("idS", "idS", "idO"))):
            data = []
            codes = []
            for _, v in zlist:
                wave = v[k]
                data.extend(
                    (
                        spectrum(wave)[1][..., 16:27].sum(-1) * 0.5 if m == 0 else slopes(wave)[..., attr]
                    ).ravel()
                )
                codes.extend(v[word].ravel())
            data = np.array(data)
            codes = np.array(codes)
            idx = np.argsort(data)
            bins = np.bincount(codes)
            a.plot(data[idx], np.arange(1, len(idx) + 1) / len(idx), color=COL[curve], label=k.upper())
            weights = 1 / bins[codes[idx]]
            a.plot(data[idx], np.cumsum(weights) / weights.sum(), color=COL[curve], ls="--")
        a.set(title=label, xlabel="训练尺度²" if m == 0 else "训练尺度/s", ylabel="累计概率")
        a.legend()
    page(
        "C4",
        "出现次数与词等权下的教师属性分布",
        "实线让每次实际出现等权，虚线先给每个发出词相同总权重，再在词内均分。",
        f,
        "分别画 X、教师 S 和残差 O。X 和 S 用 EEG-S 或 Hb-S 的词分组，O 用相应 O 词；汇总对象限于 G0 展示锚点。EEG 用绝对 α 频带能量，Hb 对两色分别拟合斜率。",
        "teacher.csv · 三项任务可用开发锚点",
    )
    f, ax = fig(1, 2)
    h = d.wave(1).reshape(-1, 2)
    u, v = d.fam[d.e, 2:, d.site]
    ax[0].plot(u, v, color=".6")
    im = ax[0].scatter(u, v, c=T, cmap="viridis")
    f.colorbar(im, ax=ax[0], label="相对事件时间 (s)")
    ax[0].set(
        xlabel="Hb-S 族", ylabel="Hb-O 族", title="同一事件十五个联合状态", xticks=range(8), yticks=range(8)
    )
    trace(ax[1], h, 10, ["HbO", "HbR"], HB, start=-5, title="实际配对位置的双颜色轨迹", unit="相对 Hb")
    for k in np.flatnonzero((np.diff(u) != 0) | (np.diff(v) != 0)) + 1:
        ax[1].axvline(T[k], lw=0.6, alpha=0.3)
    page(
        "C5",
        "Hb 两个分量的联合状态沿真实时间移动",
        f"代表候选窗口共十五格，出现 {len(set(zip(u,v)))} 种联合状态。灰线连接相邻时间，竖线标出任一分支换族。",
        f,
        "状态图的横纵坐标为各分支独立的训练词族，颜色标示两秒格起点。右图在对应传感器展示完整实测浓度变化。",
        d.meta.id[d.e],
    )
    f, ax = fig(2, 3)
    tbl = []
    for r in d.anchors.query("mod==0").itertuples():
        z = dict(np.load(d.folder / r.file))
        tbl.append((np.mean(z["o"] ** 2) / np.mean(z["x"] ** 2), r, z))
    tbl.sort(key=lambda a: a[0])
    for row, (ratio, r, z) in enumerate((tbl[0], tbl[-1])):
        x, s, o = [z[k][0].ravel() for k in ("x", "s", "o")]
        trace(
            ax[3 * row],
            np.c_[x, s, o],
            200,
            ["X", "S", "O"],
            title=f"{r.subject} · 锚点残差均方比 {ratio:.2f}",
        )
        trace(ax[3 * row + 1], np.c_[s, z["S"][0].ravel()], 200, ["教师 S", "整数解码"], title="教师约束部分")
        trace(
            ax[3 * row + 2], np.c_[o, z["O"][0].ravel()], 200, ["残差 O", "整数解码"], title="教师未解释部分"
        )
    page(
        "C6",
        "按教师残差能量分层检查整数解码",
        "在可用 EEG 锚点中选取残差／观测均方比最低与最高的锚点；同一行使用首个准入位置。",
        f,
        "分层量由锚点四个位置和全窗计算，图中各线以冻结位置训练尺度计。左图给观测、拟合及其差，后两图分别与对应分支的整数解码比较。",
        "teacher.csv、教师输入与两分支解码",
    )


def disjoint(meta, events, mod=1):
    clock = ("eeg_start", "hb_start")[mod]
    out = []
    for _, g in meta.iloc[events].sort_values(clock).groupby(["dataset", "subject", "record"]):
        end = -np.inf
        for i, t in zip(g.index, g[clock]):
            if t >= end:
                out.append(i)
                end = t + 30
    return np.asarray(sorted(out))


def longest_record(d):
    es = disjoint(d.meta, d.dv)
    g = max((g for _, g in d.meta.loc[es].groupby(["subject", "record"])), key=len)
    return g.sort_values("hb_start").index.to_numpy()


def sequences(d, page):
    f, ax = fig(3, 1)
    w = d.wave(0).ravel()
    h = d.wave(1).reshape(-1, 2)
    trace(ax[0], w, 200, ["EEG"], start=-5, unit="µV")
    ax0 = ax[0].twinx()
    ax0.plot(-5 + np.arange(len(h)) / 10, h[:, 0], color=HB[0], label="HbO")
    ax0.plot(-5 + np.arange(len(h)) / 10, h[:, 1], color=HB[1], ls="--", label="HbR")
    ax0.legend(loc="upper right")
    ax0.set_ylabel("相对 Hb")
    for a, val, title in zip(
        ax[1:],
        (d.ids[d.e, :, d.site], d.fam[d.e, :, d.site]),
        ("四流精确 ID（数字为词号）", "四流词族（数字为族号）"),
    ):
        if val.max() > 9:
            a.imshow(
                val % 10, extent=(-5, 25, 3.5, -0.5), aspect="auto", cmap="Pastel1", interpolation="nearest"
            )
            for i, j in np.ndindex(val.shape):
                a.text(T[j] + 1, i, str(val[i, j]), ha="center", va="center", fontsize=7)
            a.set(yticks=range(4), yticklabels=BRANCH, title=title, xlabel="相对事件时间 (s)")
        else:
            stripes(a, val, title)
    page(
        "D1",
        "真实事件上的四流生理时间谱",
        "该窗口四个配对通道分支都具有完整支持。以事件标记为零对齐实测电压、浓度和每一格的精确 ID 及词族。",
        f,
        "精确 ID 以格中数字识别，底色仅辅助区分相邻格。波形时间支持为 −5 至 +25 秒，词锚点每 2 秒一个；两模态的本地采样时钟分别定位。",
        d.meta.id[d.e],
    )
    es = disjoint(d.meta, d.dv)
    f, ax = fig(2, 2)
    tot = 0
    for j, (code, tag) in enumerate(((d.ids, "精确 ID"), (d.fam, "词族"))):
        bouts = []
        visits = []
        for e in es:
            prev = {}
            for word, l, r in runs(code[e, 2, 0]):
                truncated = l == 0 or r == 15
                bouts.append((d.people[e], int(word), 2 * (r - l), truncated))
                if word in prev:
                    visits.append((d.people[e], int(word), 2 * (l - prev[word])))
                prev[word] = r
        tab = pd.DataFrame(bouts, columns=["p", "w", "s", "cut"])
        tot += tab.cut.sum()
        for col, (data, a, label) in enumerate(
            (
                (tab[~tab.cut], ax[j * 2], "完整驻留"),
                (pd.DataFrame(visits, columns=["p", "w", "s"]), ax[j * 2 + 1], "离开至回访"),
            )
        ):
            for p, g in data.groupby("p"):
                a.plot(np.sort(g.s), np.arange(1, len(g) + 1) / len(g), label=p)
            a.set(title=f"Hb-S {tag} · {label}", xlabel="持续时间或间隔 (s)", ylabel="人内累计比例")
            a.legend(fontsize=7)
    page(
        "D2",
        "驻留时间、回访间隔及窗口截断",
        f"心算 Hb 首个位置的 {len(es)} 个互不重叠窗口中，精确词与词族共 {tot} 段驻留碰到窗口边界。",
        f,
        "按人和记录选择本地时钟互不重叠的完整窗口。边界段记为截断并从完整驻留曲线排除，回访只统计窗内再次进入同一词或族；曲线按人分别计算。",
        "心算开发集 Hb-S · AF3Fp1",
    )
    f, ax = fig(1, 3)
    a = d.fam[es, 2, 0, :-1].ravel()
    b = d.fam[es, 2, 0, 1:].ravel()
    cc = 8 * a + b
    count = np.bincount(cc, minlength=64).reshape(8, 8)
    p = count / np.maximum(count.sum(1, keepdims=True), 1)
    support = np.array([len(set(np.repeat(d.people[es], 14)[cc == i])) for i in range(64)]).reshape(8, 8)
    matrix(ax[0], np.where(np.eye(8), np.nan, p), "变化转移概率（含自环分母）", "后一族", "前一族")
    matrix(ax[1], support, "支持人数（含自环）", "后一族", "前一族")
    for family in range(8):
        mask = d.fam[es, 2, 0] == family
        if mask.any():
            ss = d.attr[1][es, 0, :, 1:][mask].mean(0)
            ax[2].scatter(*ss, s=45)
            ax[2].annotate(str(family), ss)
    ax[2].axvline(0, lw=0.6)
    ax[2].axhline(0, lw=0.6)
    ax[2].set(title="节点的真实双斜率", xlabel="HbO 斜率（相对 Hb/s）", ylabel="HbR 斜率")
    page(
        "D3",
        "Hb 转移方向、支持人数与节点的生理属性",
        f"心算开发集 AF3Fp1 相邻两格共 {count.sum()} 对，其中 {count.trace()} 对留在原族。",
        f,
        "每行除以从该族出发的所有机会数。概率图把自环留白，人数图保留自环。右图标出每个词族成员的平均双斜率；词族差异可与 A5 的个体分散一起读。",
        "同 D2 去重窗口、实际 Hb 双斜率",
    )
    tr = disjoint(d.meta, d.tr)
    dev = es
    lengths = range(2, 9)
    words = []
    counts = []
    ctrl = []
    example = None
    for L in lengths:
        train = Counter(
            tuple(seq[k : k + L])
            for seq in d.fam[tr, 2, 0]
            for k in range(16 - L)
            if np.any(np.diff(seq[k : k + L]))
        )
        word = train.most_common(1)[0][0]
        words.append(word)
        found = []
        null = []
        rng = np.random.default_rng(17 + L)
        for e in dev:
            seq = d.fam[e, 2, 0]
            rolls = [seq[l:r] for _, l, r in runs(seq)]
            perm = np.concatenate([rolls[i] for i in rng.permutation(len(rolls))])
            for k in range(16 - L):
                if tuple(seq[k : k + L]) == word:
                    found.append((e, k))
                if tuple(perm[k : k + L]) == word:
                    null.append((e, k))
        counts.append(len(found))
        ctrl.append(len(null))
        if L == 3:
            example = found
    f, ax = fig(1, 3)
    ax[0].plot(list(lengths), counts, "o-", label="真实")
    ax[0].plot(list(lengths), ctrl, "s--", label="驻留段重排")
    ax[0].legend()
    ax[0].set(xlabel="冻结片段长度（词）", ylabel="开发命中次数")
    for e, k in example:
        ax[1].scatter(T[k], list(dev).index(e), s=4, color=COL[0])
    ax[1].set(xlabel="相对事件时间 (s)", ylabel="去重开发窗口序号", title="三词片段命中栅格")
    if example:
        e, k = example[0]
        trace(ax[2], d.wave(1, e=e, site=0).reshape(-1, 2), 10, ["HbO", "HbR"], HB, start=-5, unit="相对 Hb")
        ax[2].axvspan(T[k], T[k] + 6, alpha=0.2)
    page(
        "D4",
        "训练发现的 2–8 词片段能否再次出现",
        f"训练中最常见且发生换族的三词片段 {tuple(map(int,words[1]))} 在开发窗口出现 {counts[1]} 次；逐窗重排完整驻留段后为 {ctrl[1]} 次。",
        f,
        "每个长度只按训练频次选一条模式，固定后检索所有同位置开发窗口。灰带标出首个真实三词实例；控制保留各段内容和长度，随机新邻接可能合并同族段。",
        "心算 Hb-S · 训练发现、开发检索",
    )
    events = longest_record(d)[:4]
    ctx = np.load(d.folder / "context.npz")
    lookup = {v: i for i, v in enumerate(ctx["events"])}
    code = d.fam[events, 2, 0].ravel()
    attr = d.attr[1][events, 0, :, 1:].reshape(-1, 2)
    state = ctx["states"][[lookup[e] for e in events], 2].reshape(-1, 96)
    f, ax = fig(1, 3)
    for a, mat, title in zip(
        ax,
        [code[:, None] != code, recurrence(attr), recurrence(state)],
        ["词族不一致 (0/1)", "双斜率 RMS 距离", "上下文状态 RMS 距离"],
    ):
        matrix(a, mat, title, "有效两秒格", "有效两秒格", cmap="magma")
        for j in range(15, len(code), 15):
            a.axhline(j - 0.5, color="white", lw=0.7)
            a.axvline(j - 0.5, color="white", lw=0.7)
    page(
        "D5",
        "同一记录内词族、双斜率与上下文状态的复现",
        f"同一人同一记录的前 {len(events)} 个互不重叠窗口，Hb 时钟起点依次为 "
        + "、".join(f"{d.meta.hb_start[e]:.1f}" for e in events)
        + " 秒。",
        f,
        "白线是窗口间断。相同行列对应同一两秒片段；深色代表更相近。状态取本位置全可见 Hb-S reader 输出。双斜率按两色求均方根距离，状态按 96 维求均方根距离。",
        d.meta.id[events[0]],
    )
    events = longest_record(d)
    f, ax = fig(3, 1)
    e = events[0]
    trace(
        ax[0],
        d.wave(1, e=e, site=0)[7].reshape(-1, 2),
        10,
        ["HbO", "HbR"],
        HB,
        unit="相对 Hb",
        title="同一记录的中央两秒",
    )
    stripes(ax[1], d.fam[e, :, 0], "第一个窗口内的四流词族")
    start = d.meta.hb_start[events[0]]
    for e in events:
        x = d.meta.hb_start[e] - start + np.arange(15) * 2
        ax[2].scatter(x, d.attr[1][e, 0, :, 1], c=d.fam[e, 2, 0], vmin=0, vmax=9, cmap="tab10", s=8)
    ax[2].set(
        xlabel="距首窗 Hb 本地时钟起点 (s)",
        ylabel="HbO 斜率（相对 Hb/s）",
        title="记录尺度 · 颜色为 Hb-S 族，缺口留白",
    )
    page(
        "D6",
        "从两秒局部到多个事件窗口的阶段演变",
        f"该记录含 {len(events)} 个去重窗口，合计覆盖 {30*len(events)} 秒，首末窗口之间跨越 {d.meta.hb_start[events[-1]]+30-start:.1f} 秒。",
        f,
        "三行依次保留 10 Hz 的双颜色轨迹、单窗十五格和长记录的实际时钟。跨窗没有观测支持的时间留白，各窗独立编码。",
        d.meta.id[events[0]],
    )
