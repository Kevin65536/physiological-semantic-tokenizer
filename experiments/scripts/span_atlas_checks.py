"""Cross-person numerical checks for interpreting the illustrated atlas panels."""

import numpy as np
import pandas as pd

from export_span_atlas import BRANCH
from span_atlas_sequences import disjoint
from span_atlas_views import COL, HB, TASK, fig, matrix


def selected_hb_pairs(d):
    """Select one changing exact bigram by train count within task/site, with fixed ties."""
    rows = []
    for seed, ids in ((17, d.ids), (43, d.ids43)):
        for task in TASK:
            mask = d.meta.task.eq(task)
            tr = disjoint(d.meta, np.flatnonzero(mask & d.train))
            dev = disjoint(d.meta, np.flatnonzero(mask & d.dev))
            for branch in (2, 3):
                words = ids[:, branch].astype(np.int64)
                pair = 1024 * words[:, :, :-1] + words[:, :, 1:]
                count = np.stack(
                    [np.bincount(pair[tr, site].ravel(), minlength=1024**2) for site in range(4)]
                )
                count[:, np.arange(1024) * 1025] = 0
                site, code = np.unravel_index(count.argmax(), count.shape)
                old, new = divmod(int(code), 1024)
                for who in sorted(set(d.people[dev])):
                    ix = dev[d.people[dev] == who]
                    where, slot = np.where(pair[ix, site] == code)
                    es = ix[where]
                    values = []
                    for e, t in zip(es, slot):
                        h = d.wave(1, e=e, site=site).reshape(15, 20, 2)
                        values.append(h[t + 1].mean(0) - h[t].mean(0))
                    mean = np.mean(values, 0) if len(values) else [np.nan, np.nan]
                    rows.append(
                        dict(
                            seed=seed,
                            task=task,
                            branch=branch,
                            site=site,
                            old=old,
                            new=new,
                            person=who,
                            train_hits=int(count[site, code]),
                            opportunities=len(ix) * 14,
                            hits=len(es),
                            events=len(set(es)),
                            hbo=mean[0],
                            hbr=mean[1],
                        )
                    )
    return pd.DataFrame(rows)


def checks(d, page, out):
    table = selected_hb_pairs(d)
    table.to_csv(out / "hb_pairs_by_person.csv", index=False)
    f, ax = fig(1, 3)
    cols = ["hbo", "hbr"]
    sel = table.query("seed==17 and task=='mental_arithmetic' and branch==2")
    a = sel.iloc[0]
    for j, k in enumerate(cols):
        ax[j].bar(sel.person, sel[k], color=HB[j])
        ax[j].axhline(0, color=".5", lw=0.7)
        ax[j].set(title=("HbO", "HbR")[j] + " 后格减前格", ylabel="相对 Hb", xlabel="开发被试")
        ax[j].tick_params(axis="x", rotation=25)
        for i, r in enumerate(sel.itertuples()):
            ax[j].annotate(f"n={r.hits}", (i, getattr(r, k) if r.hits else 0), fontsize=8)
    agg = (
        table.assign(supported=table.hits.gt(0))
        .groupby(["task", "seed", "branch"])
        .supported.sum()
        .unstack(["seed", "branch"])
    )
    matrix(ax[2], agg.to_numpy(), "各训练入选词对的开发支持人数", "种子及分支", "任务", vmin=0, vmax=5)
    ax[2].set(
        xticks=range(4),
        xticklabels=[f"{k}/{BRANCH[b]}" for k, b in agg.columns],
        yticks=range(4),
        yticklabels=[TASK[k] for k in agg.index],
    )
    ax[2].tick_params(axis="x", rotation=28)
    count = int((sel.hits > 0).sum())
    updown = ((sel.hbo > 0) & (sel.hbr < 0)).sum()
    page(
        "hb_pairs",
        "精确 Hb 词序能否对应跨人一致的实测方向",
        f"心算 Hb-S 训练入选的 {a.old}→{a.new} 在开发命中 {sel.hits.sum()} 次，覆盖 {count}/{len(sel)} 人。"
        + (
            f"其中 {updown} 人的平均变化为 HbO 上升且 HbR 下降。"
            if count
            else "该词对的双颜色变化方向在开发面板中无可用观测。"
        ),
        f,
        "各任务、分支、种子在互不重叠训练窗按位置和精确变化词对计数，取最高频者，平局取位置、ID 排序首项。开发只查冻结词对。每次计算后一格减前一格的两秒实测均值，先在人内平均，n=0 留白。",
        "hb_pairs_by_person.csv · 所有机会、无命中者及两颜色方向",
    )
    # Same frozen three-family motif as D4. Compare actual trajectories across people.
    from collections import Counter

    train = disjoint(d.meta, d.tr)
    dev = disjoint(d.meta, d.dv)
    seq = d.fam[:, 2, 0]
    counts = Counter(
        tuple(row[k : k + 3]) for row in seq[train] for k in range(13) if np.any(np.diff(row[k : k + 3]))
    )
    motif = counts.most_common(1)[0][0]
    mapping = np.array(d.summary["family_training_alignment"][2]["mapping"])
    alternate = mapping[d.maps43[2][d.ids43[:, 2, 0]]]
    people = sorted(set(d.people[dev]))
    summary, members, controls = [], [], []
    hit_sets = {}
    f, ax = fig(2, 3)
    from src.analysis.span_atlas import runs

    for row, (seed, sequence) in enumerate(((17, seq), (43, alternate))):
        matches = []
        for ev in dev:
            values = d.wave(1, e=ev, site=0).reshape(300, 2)
            positions = np.flatnonzero(
                (np.lib.stride_tricks.sliding_window_view(sequence[ev], 3) == motif).all(-1)
            )
            for k in positions:
                wave = values[20 * k : 20 * (k + 3)]
                matches.append((ev, d.people[ev], k, wave - wave[:20].mean(0)))
                members.append((seed, ev, d.people[ev], k))
        hit_sets[seed] = {(e, k) for e, _, k, _ in matches}
        for who in people:
            hit = [wave for _, p, _, wave in matches if p == who]
            if not hit:
                summary.append((seed, who, 0, 0, np.nan, np.nan))
                continue
            y = np.mean(hit, 0)
            for c in range(2):
                a = ax[3 * row + c]
                a.plot(np.arange(60) / 10, y[:, c], label=f"{who} (n={len(hit)})")
                a.set(
                    title=f"种子 {seed} · " + ("HbO", "HbR")[c],
                    xlabel="片段内时间 (s)",
                    ylabel="相对首格的 Hb 变化",
                )
                a.axhline(0, lw=0.5, color=".5")
            summary.append(
                (seed, who, len(hit), len({e for e, p, _, _ in matches if p == who}), *y[-20:].mean(0))
            )
        data = pd.DataFrame(summary, columns=["seed", "person", "hits", "events", "HbO", "HbR"])
        data[data.seed == seed].set_index("person")[["HbO", "HbR"]].plot.bar(
            ax=ax[3 * row + 2], rot=15, color=HB
        )
        ax[3 * row + 2].set(title="末格减首格的平均变化", ylabel="相对 Hb")
        for a in ax[3 * row : 3 * row + 2]:
            a.legend(fontsize=7)
        rng = np.random.default_rng(200 + seed)
        null = np.zeros(499, int)
        for ev in dev:
            blocks = [sequence[ev, l:r] for _, l, r in runs(sequence[ev])]
            for it in range(len(null)):
                perm = np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
                null[it] += np.sum(
                    (perm[:-2] == motif[0]) & (perm[1:-1] == motif[1]) & (perm[2:] == motif[2])
                )
        controls.extend((seed, i, n) for i, n in enumerate(null))
    data.to_csv(out / "hb_family_motif_people.csv", index=False)
    pd.DataFrame(members, columns=["seed", "event", "person", "slot"]).to_csv(
        out / "hb_family_motif_members.csv", index=False
    )
    nulls = pd.DataFrame(controls, columns=["seed", "draw", "hits"])
    nulls.to_csv(out / "hb_family_motif_shuffle.csv", index=False)
    overlap = len(hit_sets[17] & hit_sets[43])
    agree = data.eval("HbO<0 and HbR>0").sum()
    page(
        "hb_trajectory",
        "心算三词片段在两个种子中均对应 HbO 下降、HbR 上升",
        f"种子 17 的 {tuple(map(int,motif))} 片段命中 {len(hit_sets[17])} 次；训练映射对齐种子 43 后命中 {len(hit_sets[43])} 次，其中 {overlap} 次在同一事件同一格起始。{agree}/{len(data)} 个被试×种子的平均轨迹为 HbO 下降、HbR 上升。",
        f,
        "每行是一个种子，先逐成员减首格均值，再在人内平均六秒双颜色轨迹。种子共用四名开发被试。种子 17 有一人仅一次命中；D4 的序列对照与本页的生理轨迹分开检验。",
        "hb_family_motif_people.csv、hb_family_motif_members.csv · 与 D4 同一训练发现",
    )
    f, ax = fig(1, 2)
    for a, seed in zip(ax, (17, 43)):
        n = nulls.loc[nulls.seed == seed, "hits"]
        a.hist(n, bins=np.arange(n.min() - 0.5, n.max() + 1.5), color=COL[0])
        a.axvline(len(hit_sets[seed]), color=COL[1], label="真实命中", lw=2)
        a.legend()
        a.set(
            title=f"种子 {seed} · 重排 P2.5–P97.5：{np.quantile(n,.025):.0f}–{np.quantile(n,.975):.0f}",
            xlabel="同一候选的命中数",
            ylabel="重排次数",
        )
    page(
        "hb_order_control",
        "保留整段驻留后的重复重排参照",
        "固定训练选出的三词模式及跨种子对应关系，在每种子相同的去重开发窗口中独立重排 499 次。橙线为原始顺序，直方图为窗内完整驻留段的重排结果。",
        f,
        "每次在窗内置换驻留段的顺序，保留原段的内容、长度及词频，新拼接处同族可能相连。区间是重排命中数的描述性分位范围；四名开发被试与模型均固定，未作多重比较校正。",
        "hb_family_motif_shuffle.csv · 各种子全部 499 次重排计数",
    )
    rows = []
    for seed in (17, 43):
        for e in d.reader_events:
            z = np.load(d.replay / f"seed_{seed}" / f"reader_{e}.npz")
            maps = d.maps if seed == 17 else d.maps43
            for b in range(4):
                key = str(b)
                mask = z[key + "mask"]
                base = z[key + "top"][:, 0]
                alt = z[key + "swap_id"]
                rows.append(
                    dict(
                        seed=seed,
                        event=e,
                        person=d.people[e],
                        task=d.meta.task[e],
                        branch=b,
                        masked=int(mask.sum()),
                        swap_changed=int((maps[b][base[mask]] != maps[b][alt[mask]]).sum()),
                        mean_state_delta=np.linalg.norm(z[key + "swap_state"] - z[key + "final"], axis=-1)[
                            mask
                        ].mean(),
                        same_family=(
                            maps[b][z[key + "top"][mask]] == maps[b][z[key + "true"][mask]][:, None]
                        ).mean(),
                        top5_mass=z[key + "prob"][mask].sum(-1).mean(),
                    )
                )
    data = pd.DataFrame(rows)
    data.to_csv(out / "reader_cases.csv", index=False)
    f, ax = fig(1, 3)
    data["fraction"] = data.swap_changed / data.masked
    for j, (field, label) in enumerate(
        (
            ("fraction", "交换后首选族改变比例"),
            ("mean_state_delta", "隐藏格的连续状态差"),
            ("top5_mass", "前五个候选的概率总量"),
        )
    ):
        agg = (
            data.groupby(["person", "seed", "branch"])[field]
            .mean()
            .groupby(["seed", "branch"])
            .mean()
            .unstack(0)
        )
        agg.index = BRANCH
        agg.plot.bar(ax=ax[j], rot=0, color=COL[:2])
        ax[j].set(title=label, xlabel="", ylabel="人内先平均")
    page(
        "reader_cases",
        "两个种子对真实片段交换的反应",
        f"在每种子 17 个被试×任务首例的四分支中，交换后 {int(data.swap_changed.sum())}/{int(data.masked.sum())} 个隐藏目标改变首选词族。",
        f,
        "分母包含两种子和重复窗口位置，只表示诊断机会。各柱在固定种子、分支下先在人内对任务平均，再对人平均。源端只交换同一位置相邻两个真实片段，目标与掩码保持固定。",
        "reader_cases.csv · 两种子原生 reader 重放",
    )
    counts = np.zeros(4, int)
    n = 0
    for e in np.flatnonzero(d.dev):
        for m in (0, 1):
            with np.load(d.folder / f"native_{e}_{m}.npz") as v:
                ref = d.ids[e, 2 * m : 2 * m + 2]
                counts[2 * m : 2 * m + 2] += (v["ids"][:, v["paired_sites"]] != ref).sum((1, 2))
            n += ref.size
    ex = pd.read_csv(d.fit / "examples.csv")
    diffs = []
    with np.load(d.fit / "examples.npz") as ref:
        for r in ex.itertuples():
            e = int(d.meta.index[d.meta.id == r.id][0])
            for m in (0, 1):
                for k, orig in (("x", f"_obs{m}"), ("S", f"_{m}S"), ("O", f"_{m}O")):
                    diffs.append(
                        dict(
                            event=e,
                            site=r.site,
                            mod=m,
                            field=k,
                            max_abs=float(np.abs(d.data[m, k][e, r.site] - ref[r.key + orig]).max()),
                        )
                    )
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "member_replay.csv", index=False)
    f, ax = fig(1, 2)
    ax[0].bar(BRANCH, counts, color=COL)
    ax[0].set(title="全原生通道与保留四位置 ID 的差异数", ylabel="开发位置×两秒格")
    for k, g in diffs.groupby("field"):
        ax[1].plot(np.sort(g.max_abs), np.arange(1, len(g) + 1) / len(g), label=k)
    ax[1].set(
        xlabel="回放最大绝对差（模型输入／解码尺度）",
        ylabel="累计样例比例",
        title="与联合模型保留真实成员逐项核验",
    )
    ax[1].legend()
    page(
        "replay_check",
        "同一位置跨两种模型入口的数值核验",
        f"原生全通道回放与保留四位置整数表共同核对 {n:,} 个开发发词，{n-counts.sum():,} 个相同，{counts.sum()} 个不同。",
        f,
        f"两入口的窗口、通道、种子和码本逐项对齐。另与 {len(ex)} 条保留样例比较，输入绝对差最大 {diffs.query('field==\"x\"').max_abs.max():.2g}；S/O 解码最大 {diffs.query('field!=\"x\"').max_abs.max():.2g}。序列以原始 ID 表为准，原生布局及模型行为使用实际重放。",
        "member_replay.csv、tokens.npz、全原生回放",
    )
