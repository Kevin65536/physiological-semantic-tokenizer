"""A–C. Member phenotypes, code geometry and component composition."""

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist, squareform

from span_atlas_views import BRANCH, COL, HB, T, fig, matrix, trace, grouped_wave, stripes
from src.analysis.span_atlas import burst_envelope, person_interval, runs, slopes, spectrum


def teacher_members(d):
    rows = []
    for a in d.anchors.itertuples():
        z = dict(np.load(d.folder / a.file))
        rows.append((a, z))
    return rows


def tokens(d, page):
    teachers = teacher_members(d)
    eeg = [(a, z) for a, z in teachers if a.mod == 0]
    word = int(pd.Series(np.concatenate([z["idS"].ravel() for _, z in eeg])).value_counts().index[0])
    f, axs = fig(2, 3)
    arrays = []
    people = []
    for a, z in eeg:
        s, t = np.where(z["idS"] == word)
        for j, k in zip(s, t):
            arrays.append([z[key][j, k] for key in ("x", "s", "o", "S", "O")])
            people.append(a.subject)
    v = np.array(arrays)
    people = np.array(people)
    for ax, x, title in zip(
        axs,
        [*v.transpose(1, 0, 2), v[:, 3] + v[:, 4] - v[:, 0]],
        ["完整观测 X", "教师 S", "教师残差 X−S", "整数解码 S", "整数解码 O", "解码和减 X"],
    ):
        grouped_wave(ax, x, people, 200, title)
    page(
        "A1",
        "单词多视图实测卡",
        f"G0 开发锚点中出现最多的 EEG-S 词 {word} 有 {len(v)} 个成员，来自 {len(set(people))} 人。每条线是一人的成员均值。",
        f,
        "同一物理片段贯穿六图。纵轴为按冻结位置训练尺度归一化的电压，阴影表示成员分散。选词仅描述这些锚点。",
        "teacher.csv 与逐锚点整数解码",
    )
    f, axs = fig(2, 2)
    summaries = []
    for b, ax in enumerate(axs):
        ee, ss, tt = np.indices(d.ids[d.dev, b].shape).reshape(3, -1)
        ev = np.flatnonzero(d.dev)[ee]
        # RMS heterogeneity in model units to avoid mixing dataset-native Hb units.
        rms = d.attr[b // 2][ev, ss, tt, 0] / d.scale[ev, b // 2, ss]
        g = pd.DataFrame(dict(word=d.ids[ev, b, ss, tt], person=d.people[ev], event=ev, rms=rms)).groupby(
            "word"
        )
        q = g.rms.quantile([0.1, 0.9]).unstack()
        n = g.person.nunique()
        events = g.event.nunique()
        ax.scatter(n, q[0.9] - q[0.1], s=3 + 2 * np.log1p(events), alpha=0.35, c=COL[b])
        ax.set(
            title=f"{BRANCH[b]} · {len(n)}/{len(d.maps[b])} 词",
            xlabel="支持人数",
            ylabel="词内 RMS 的 P90−P10（模型尺度）",
        )
        summaries.append(f"{(n==1).sum()}/{len(n)}")
    page(
        "A2",
        "全词支持与词内异质性",
        "开发集中仅一人支持的词数／发出词数，按四分支顺序为 " + "、".join(summaries) + "。",
        f,
        "每点是一个精确 ID，点面积随独立事件数的对数增大。分母包含所有任务、四个配对位置和有效的两秒片段。",
        "事件发词表与训练尺度",
    )
    e, t = d.matches(0)
    x = d.data[0, "x"][e, 0, t] * d.scale[e, 0, 0, None]
    hz, p = spectrum(x)
    med = np.mean([p[d.people[e] == who].mean(0) for who in np.unique(d.people[e])], 0)
    band = (hz >= 2) & (hz <= 40)
    bgfit = band & ~((hz >= 7) & (hz <= 15))
    slope, intercept, *_ = stats.theilslopes(np.log10(med[bgfit].clip(1e-12)), np.log10(hz[bgfit]))
    bg = 10**intercept * hz[band] ** slope
    f, axs = fig(1, 3)
    axs[0].semilogy(hz[band], med[band], label="实测 PSD")
    axs[0].semilogy(hz[band], bg, "--", label="幂律背景")
    axs[0].legend()
    axs[1].plot(hz[band], med[band] / (0.5 * med[band].sum()))
    resid = 10 * np.log10(med[band] / bg)
    al = (hz[band] >= 8) & (hz[band] <= 13)
    peak = hz[band][al][np.argmax(resid[al])]
    axs[2].plot(hz[band], resid)
    axs[2].axvline(peak, color=COL[1], ls="--")
    for ax, lab in zip(axs, ["绝对 PSD (µV²/Hz)", "相对 PSD (1/Hz)", "相对拟合背景 (dB)"]):
        ax.set(xlabel="频率 (Hz)", ylabel=lab)
    page(
        "A3",
        "同词成员的绝对谱、相对谱和周期峰",
        f"心算 F3 的训练高频 EEG-S 词 {d.words[0]} 在开发集有 {len(x)} 个成员。8–13 Hz 中高出背景最多的位置为 {peak:g} Hz。",
        f,
        "200 Hz 缓存电压；2 秒 Hann 窗，频率间距 0.5 Hz，先人内平均再人间等权。相对谱除以 2–40 Hz 积分；背景为排除 7–15 Hz 的稳健对数直线。",
        "事件发词表、缓存电压",
    )
    ei, ti = e[0], t[0]
    w = d.wave(0, e=ei, site=0).ravel()
    filt, env = burst_envelope(w)
    sl = slice(ti * 400, (ti + 1) * 400)
    threshold = np.percentile(env, 75)
    times = np.arange(400) / 200
    f, axs = fig(2, 3)
    axs[0].plot(times, w[sl])
    axs[0].set(title="未对齐实测电压", ylabel="µV")
    freq, time, power = signal.spectrogram(w[sl], fs=200, nperseg=100, noverlap=80)
    axs[1].pcolormesh(time, freq[:22], 10 * np.log10(power[:22] + 1e-12), shading="auto")
    axs[1].set(title="片段时频功率 (dB µV²/Hz)", ylabel="Hz")
    axs[2].plot(times, env[sl])
    axs[2].axhline(threshold, ls="--", color=COL[1])
    axs[2].set(title="8–13 Hz 包络与窗内 P75 阈值", ylabel="µV")
    durations = []
    cycles = []
    asym = []
    for on, start, end in runs(env[sl] > threshold):
        if on:
            axs[3].hlines(1, start / 200, end / 200, lw=8)
            durations.append((end - start) / 200)
            cycles.append(len(signal.find_peaks(filt[sl][start:end])[0]))
    axs[3].set(title="阈上突发与持续时间", xlim=(0, 2), yticks=[])
    for wave in x[:24]:
        bandwave = signal.sosfiltfilt(signal.butter(3, [8, 13], fs=200, btype="bandpass", output="sos"), wave)
        peaks = signal.find_peaks(bandwave)[0]
        for l, r in zip(peaks, peaks[1:]):
            asym.append(np.argmin(bandwave[l:r]) / (r - l))
        if len(peaks):
            axs[4].plot(np.arange(400) / 200 - peaks[0] / 200, wave, alpha=0.25)
    axs[4].set(title="首个 α 峰对齐（最多 24 成员）", ylabel="µV")
    axs[5].hist(asym, bins=12)
    axs[5].set(title="峰至谷时长／相邻峰周期", xlabel="周期比例", ylabel="周期数")
    for ax in axs[:5]:
        ax.set_xlabel("时间 (s)")
    page(
        "A4",
        "振荡突发与周期形态",
        f"词 {d.words[0]} 的首个开发成员有 {len(durations)} 段超过本窗包络 P75，累计 {sum(durations):.2f} 秒，段内检测到 {sum(cycles)} 个峰。",
        f,
        "包络在完整 30 秒以 8–13 Hz 双向滤波后取 Hilbert 幅度；与阈线相交定义突发，端点可能截断。灰度叠线仅用于比较相位对齐。",
        "事件发词表、200 Hz 电压",
    )
    e, t = d.matches(2)
    h = (d.data[1, "x"][e, 0, t] * d.scale[e, 1, 0, None]).reshape(-1, 20, 2)
    ds = slopes(h.reshape(-1, 40))
    f, axs = fig(1, 2)
    for a in h[:60]:
        axs[0].plot(a[:, 0], a[:, 1], color="gray", alpha=0.2)
        im = axs[0].scatter(*a.T, c=np.arange(20) / 10, s=5, cmap="viridis", vmin=0, vmax=1.9)
    f.colorbar(im, ax=axs[0], label="片段内时间 (s)")
    axs[0].set(xlabel="HbO", ylabel="HbR", title="双颜色相图 · 最多 60 个成员")
    for who in np.unique(d.people[e]):
        a = ds[d.people[e] == who]
        axs[1].scatter(*a.T, s=8, alpha=0.45, label=who)
    axs[1].axhline(0, lw=0.6)
    axs[1].axvline(0, lw=0.6)
    axs[1].legend()
    axs[1].set(xlabel="HbO 斜率", ylabel="HbR 斜率", title="每点是一个两秒词成员")
    page(
        "A5",
        "HbO 与 HbR 的相图和双斜率",
        f"心算 AF3Fp1 的 Hb-S 词 {d.words[2]} 在开发集有 {len(e)} 个成员，其中两种斜率反向的比例为 {np.mean(ds.prod(1)<0):.1%}。",
        f,
        "坐标使用 Single-Trial 相对 Hb 单位，已减本窗前 5 秒均值。斜率为 20 个 10 Hz 样本对时间的一元最小二乘系数，单位为相对 Hb/s。",
        "事件发词表、Hb 双颜色样本",
    )
    ev, slot = e[0], t[0]
    h = d.wave(1, e=ev, site=0).reshape(-1, 2)
    f, axs = fig(2, 1)
    trace(axs[0], np.c_[h.sum(1), h[:, 0] - h[:, 1]], 10, ["HbO+HbR", "HbO−HbR"], start=-5, unit="相对 Hb")
    axs[0].axvspan(T[slot], T[slot] + 2, alpha=0.2)
    stripes(axs[1], d.fam[ev, :, 0])
    page(
        "A6",
        "Hb 总量和差值沿词序的变化",
        f"与词 {d.words[2]} 对应的首个实测成员位于 {T[slot]} 至 {T[slot]+2} 秒，阴影标出该词。",
        f,
        "上图给两种 Hb 的和、差，下图每格标出两秒词族编号。四行词族各自独立编号；本图坐标描述两个色团的共同变化与分化。",
        d.meta.id[ev],
    )
    ev, slot = d.matches(0)[0][0], d.matches(0)[1][0]
    f, axs = fig(3, 1)
    w = d.wave(0, e=ev, site=0).ravel()
    trace(axs[0], burst_envelope(w)[1], 200, ["α 包络"], start=-5, unit="µV")
    trace(axs[1], d.wave(1, e=ev, site=0).reshape(-1, 2), 10, ["HbO", "HbR"], HB, start=-5, unit="相对 Hb")
    for ax in axs[:2]:
        ax.axvspan(T[slot], T[slot] + 2, alpha=0.2)
    stripes(axs[2], d.fam[ev, :, 0])
    page(
        "A7",
        "以单词为中心回看完整生理窗口",
        f"心算 F3 首次发出所选 EEG-S 词 {d.words[0]} 的开发窗口，阴影位于相对事件 {T[slot]} 秒。",
        f,
        "同一实测事件的 EEG 与 Hb 分别由本模态同步标记定位，展示事件前 5 秒至事件后 25 秒；每行离散序列覆盖十五格。",
        d.meta.id[ev],
    )
    records = []
    for a, z in teachers:
        for direction in (-1, 1):
            for b, key in enumerate("SO"):
                name = f"shift{direction}{key}"
                if name not in z:
                    continue
                orig = slice(1, None) if direction > 0 else slice(None, -1)
                new = slice(None, -1) if direction > 0 else slice(1, None)
                u = z["id" + key][:, orig]
                v = z[name][:, new]
                m = d.maps[2 * a.mod + b]
                diff = z[f"new{direction}{key}"][:, new] - z[f"orig{direction}{key}"][:, orig]
                records.append(
                    [a.subject, 2 * a.mod + b, (u == v).mean(), (m[u] == m[v]).mean(), diff.mean()]
                )
    df = pd.DataFrame(records, columns=["subject", "branch", "id", "family", "distance"])
    avg = df.groupby(["subject", "branch"]).mean().groupby("branch").mean()
    f, axs = fig(1, 2)
    avg[["id", "family"]].plot.bar(ax=axs[0], color=COL[:2], rot=0)
    axs[0].set(ylabel="相同归属的比例", xticklabels=BRANCH)
    avg.distance.plot.bar(ax=axs[1], color=COL, rot=0)
    axs[1].set(ylabel="赋码距离变化（新减原）", xticklabels=BRANCH)
    page(
        "A8",
        "同一两秒片段换到相邻上下文后重新赋码",
        f"在 {df.subject.nunique()} 位开发被试的可用相邻 G0 锚点中，四分支保持精确 ID 的人均比例分别为 "
        + "、".join(f"{s:.1%}" for s in avg.id)
        + "。",
        f,
        "只在相邻完整锚点均被准入时平移 2 秒，比较重叠的 14 格。两窗使用同一 G0 坐标；先对同人同分支平均。右图为编码向量到所选码字的距离差。",
        "teacher.csv、相邻锚点重新编码",
    )


def geometry(d, page):
    z = d.dictionary
    f, axs = fig(1, 4)
    for ax, k, label in zip(
        axs,
        ["vec", "dec", "wave", "psd"],
        ["码向量", "S 整数解码 (µV)", "实测电压 (µV)", "实测 PSD (µV²/Hz)"],
    ):
        matrix(ax, squareform(pdist(z[k])), label, "词序", "词序", cmap="viridis")
    page(
        "B1",
        "同一词序下的码本、解码和实测距离",
        "训练集中频次最高的 32 个心算 F3 EEG-S 词，按训练码向量第一主成分排序。各图使用相同词序。",
        f,
        "每格为两个词在相应空间的欧氏距离。实测及解码先在各人内按词平均，再对支持该词的人等权平均；缺少开发成员留白。色条按各自单位标定。",
        "训练发词、码向量及开发成员",
    )
    f, axs = fig(1, 3)
    ids = z["ids"]
    dist = pdist(z["vec"])
    bins = np.quantile(dist, np.linspace(0, 1, 6))
    gr = np.digitize(dist, bins[1:-1])
    allcurves = []
    for who in sorted(set(d.people[d.dv])):
        e = d.dv[d.people[d.dv] == who]
        a = d.ids[e, 0, 0].ravel()
        v = d.attr[0][e, 0].reshape(-1, 3)
        per = np.array([v[a == word].mean(0) if (a == word).any() else [np.nan] * 3 for word in ids])
        curves = []
        for j in range(3):
            delta = pdist(per[:, j, None])
            curves.append(
                [
                    np.nanmean(delta[gr == i]) if np.isfinite(delta[gr == i]).any() else np.nan
                    for i in range(5)
                ]
            )
        allcurves.append(curves)
    c = np.array(allcurves)
    for j, (ax, label) in enumerate(zip(axs, ["RMS (µV)", "绝对 α 功率 (µV²)", "峰频 (Hz)"])):
        for row in c:
            ax.plot(np.arange(5) + 1, row[j], alpha=0.35)
        lo, hi = person_interval(c[:, j])
        ax.fill_between(np.arange(5) + 1, lo, hi, alpha=0.15)
        ax.plot(np.arange(5) + 1, np.nanmean(c[:, j], 0), color="black")
        ax.set(xlabel="码向量距离五分位（近 → 远）", ylabel="属性绝对差", title=label, xticks=range(1, 6))
    page(
        "B2",
        "原码空间的多属性近邻曲线",
        f"以训练选出的 {len(ids)} 词构成 {len(dist)} 对；分别在 {len(c)} 名心算开发被试内比较同一对词的实测属性。",
        f,
        "横轴分箱完全由码向量决定。细线为个人，黑线为支持者均值；阴影按人有放回重采样 2,000 次得到描述性 95% 区间，稀少成员会扩大波动。",
        "训练码向量与开发人内词属性",
    )
    f, axs = fig(2, 3)
    layout = z["layout"]
    for ax, val, label in zip(
        axs,
        [*z["attr"].T, z["n"], z["counts"], z["error"]],
        ["RMS (µV)", "α (µV²)", "峰频 (Hz)", "开发人数", "训练出现次数", "解码和 RMSE (µV)"],
    ):
        im = ax.scatter(*layout.T, c=val, cmap="viridis", s=35)
        f.colorbar(im, ax=ax)
        ax.set(title=label, xlabel="PC1", ylabel="PC2")
    page(
        "B3",
        "固定码本地图上的六种属性",
        "同一批训练选词在六幅图中共享相同位置。可对照高 α 区域的幅度、跨人支持和整数解码误差。",
        f,
        "PCA 投影由 32 个训练高频词的 128 维向量确定。颜色为右侧色条所示属性；连续邻域关系由 B1、B2 的原空间距离计算。",
        "训练码本 PCA 和同词开发属性",
    )
    keep = np.flatnonzero(z["n"] > 0)
    walk = [keep[np.argmax(z["counts"][keep])]]
    while len(walk) < min(6, len(keep)):
        remaining = np.setdiff1d(keep, walk)
        walk.append(remaining[np.argmin(z["dist"][walk[-1], remaining])])
    f, axs = fig(2, 3)
    for ax, i in zip(axs, walk):
        e, t = d.matches(0, z["ids"][i])
        w = d.data[0, "x"][e[0], 0, t[0]] * d.scale[e[0], 0, 0]
        decode = d.data[0, "S"][e[0], 0, t[0]] * d.scale[e[0], 0, 0]
        trace(
            ax,
            np.c_[w, decode],
            200,
            ["实测", "解码 S"],
            title=f"ID {z['ids'][i]} · α {z['attr'][i,1]:.2g} µV²",
            unit="µV",
        )
    page(
        "B4",
        "沿真实发出的近邻词逐步行走",
        "从训练频次最高且有开发成员的词出发，每步取候选中尚未访问的最近原码向量。按行阅读六个实际词。",
        f,
        "每词展示首个开发成员及对应完整上下文的整数 S 解码。标题中的 α 为该词被试等权绝对功率；一个波形与其词级均值分别代表实例和群体。",
        "B1 候选词与整数解码",
    )
    f, axs = fig(2, 1)
    dn = dendrogram(
        linkage(z["vec"], method="ward"),
        labels=z["ids"].astype(str),
        ax=axs[0],
        leaf_rotation=90,
        leaf_font_size=7,
    )
    axs[0].set(ylabel="Ward 合并距离", title="训练高频词的码向量层级")
    wave = z["wave"][dn["leaves"]]
    matrix(axs[1], wave, "同序实测平均电压 (µV)", "片段内样本（200 Hz）", "树叶顺序", cmap="RdBu_r")
    page(
        "B5",
        "词族层级与同序实测波形",
        "训练码向量构树，叶节点从左到右与下方热图从上到下一一对应。相邻码字可在实测波形中呈现不同细节。",
        f,
        "Ward 层级展示不同聚合尺度；开发波形未参与构树。每行是一个实际 ID 的被试等权平均电压，节律成员的相位差会减弱行均值。",
        "B1 训练词、开发波形",
    )
    f, axs = fig(2, 3)
    agrees = []
    for b in range(4):
        f43 = d.maps43[b][d.ids43[:, b]]
        mat = np.bincount((8 * d.fam[d.train, b].astype(int) + f43[d.train]).ravel(), minlength=64).reshape(
            8, 8
        )
        matrix(
            axs[b],
            mat / np.maximum(mat.sum(1, keepdims=True), 1),
            BRANCH[b],
            "种子 43 词族",
            "种子 17 词族",
            vmin=0,
            vmax=1,
        )
        mapping = np.array(d.summary["family_training_alignment"][b]["mapping"])
        # Owner maps the alternate family to the reference family.
        agrees.append((d.fam[d.dev, b] == mapping[f43[d.dev]]).mean())
    axs[4].bar(range(4), agrees, color=COL)
    axs[4].set(xticks=range(4), xticklabels=BRANCH, title="训练对应关系在开发格子的吻合率", ylim=(0, 1))
    from export_span_atlas import read

    for seed, mk in ((17, "o"),):
        a = read(d.fit.parent / f"joint_{seed}/warm_start_alignment.json")
        axs[5].plot([x["train_agreement"] for x in a], marker=mk, label=str(seed))
    axs[5].set(xticks=range(4), xticklabels=BRANCH, title="联合训练前后 · 训练格子的一致率", ylim=(0, 1))
    axs[5].legend()
    page(
        "B6",
        "两种种子和联合训练阶段之间的词族对应",
        f"种子 17 与 43 的 EEG-S 八族训练匹配率为 {d.summary['family_training_alignment'][0]['train_agreement']:.1%}；按同一映射，在开发格子为 {agrees[0]:.1%}。",
        f,
        "左侧四幅每行按训练出现次数归一，分散的行表示一个词族在另一种子中被拆分。开发统计按真实出现计数；右下为种子 17 与热启动词族的最佳训练对应。",
        "family_training_alignment、warm_start_alignment.json、双种子发词",
    )
