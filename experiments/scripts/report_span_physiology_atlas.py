"""Render a searchable bitmap-figure report for both retained span suites."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from export_span_atlas import DEFAULT, PARENT, expanded, inspect_event, models, native
from report_task_pattern_expansion import Report
from span_atlas_views import BRANCH, COL, HB, TASK, Evidence, fig, matrix, trace, stripes
from span_atlas_dictionary import tokens, geometry
from span_atlas_sequences import components, sequences
from span_atlas_space import NativePopulation, spatial, coupling, head
from span_atlas_reader import reader
from span_atlas_checks import checks
from span_atlas_population import population, phenotype
from src.analysis.typed_span_patterns import pattern_fields


def summary(d, page):
    f, ax = fig(1, 2)
    support = pd.DataFrame(d.summary["support"])
    g = support.pivot(index="task", columns="split", values="events").rename(index=TASK)
    g.plot.barh(ax=ax[0], color=COL[:2])
    ax[0].set(xlabel="事件窗数", ylabel="", title="固定公开训练／开发事件名册")
    x = d.exact.groupby(["task", "stream", "control"]).rate.mean().unstack()
    h = (x.observed - x.shuffled).unstack() * 100
    matrix(ax[1], h, "真实词序减保词频重排（百分点）", "分支", "任务", cmap="YlGnBu")
    ax[1].set(
        xticks=range(4), xticklabels=BRANCH, yticks=range(len(h)), yticklabels=[TASK[t] for t in h.index]
    )
    page(
        "overview",
        "生理词义、词序和掩码预训练图谱",
        "真实相邻 ID 对在全部 16 个任务×分支组合中都比重排更常见于训练词对表。16 个训练入选跨模态候选中，0 个通过双种子跨人筛选。",
        f,
        "对象是四分支在真实位置发出的两秒词，编码可使用完整 30 秒上下文。覆盖率只统计发生换词的相邻对，先按人及种子等权。后文 A–F 回到实测与解码，G 检查全通道 reader。",
        "typed_span_expanded/20261127_v2 · events.csv / exact_bigram_people.csv / summary.json",
    )
    f, ax = fig(1, 2)
    n = []
    for b in range(4):
        train = set(d.ids[d.train, b].ravel())
        de = set(d.ids[d.dev, b].ravel())
        n.append((len(train), len(de), len(train & de)))
    pd.DataFrame(n, index=BRANCH, columns=["训练发出", "开发发出", "两者交集"]).plot.bar(
        ax=ax[0], rot=0, color=COL[:3]
    )
    ax[0].set(ylabel="不同精确 ID 数", title="主展示种子 17 的词表覆盖")
    counts = d.meta.groupby(["split", "dataset"]).subject.nunique().unstack()
    counts.plot.bar(ax=ax[1], rot=0, color=COL[:2])
    ax[1].set(ylabel="独立被试", xlabel="", title="同一人可贡献多个任务或窗口")
    page(
        "design",
        "数据、分解目标与示例的选择",
        "两数据集有 29 名训练被试、9 名开发被试。训练固定词族和候选；所有实测图只从相应公开分区提取，主图使用种子 17。",
        f,
        "两种子均有四位置完整发词。所有开发事件重放原生位置，17 个被试×任务首例用于双种子行为检查。教师页使用同批开发锚点首例。EEG 200 Hz；Hb 10 Hz。Single-Trial 为相对 Hb，Simultaneous 为 µM。",
        "两套 resolved.yaml、G0 开发锚点与原生布局",
    )


def card(d, page, output):
    q = d.ex
    e = int(q.event_index)
    s = int(q.site)
    a, b, c, h = pattern_fields(int(q.word))
    members = d.members[(d.members.task == q.task) & (d.members.path == q.path)]
    panels = pd.read_csv(PARENT / "same_motif_people.csv")
    g = panels[(panels.task == q.task) & (panels.path == q.path) & (panels.seed == 17)]
    row = d.meta.iloc[e]
    nets, net, gains = models(17, "cpu")
    panel = native.Panel("validation", gains)
    i = int(np.flatnonzero(panel.meta.id == row.id)[0])
    sample = panel[i]
    layout = panel.layouts[panel.reader.samples[panel.index[i]]["join_key"]]
    names = [expanded.CFG["sites"][row.task][m][s] for m in (0, 1)]
    site = [layout["names"][m].index(names[m]) for m in range(2)]
    with torch.inference_mode():
        inspect_event(nets, net, native.collate([sample])[0], site, output / "card_trace.npz")
    probe = np.load(output / "card_trace.npz")
    f, ax = fig(2, 3)
    stripes(ax[0], d.fam[e, :, s], f"模式 SS：{a}→{b} / {c}→{h}")
    for rr in members.groupby("subject").head(1).itertuples():
        wave = d.wave(1, e=rr.event_index, site=s).reshape(-1, 2)
        tt = np.arange(300) / 10 - 2 * rr.hb_slot
        for j in range(2):
            ax[1].plot(tt, wave[:, j], color=HB[j], ls=("-", "--")[j], alpha=0.65)
    ax[1].set(
        xlim=(-4, 8),
        title="逐人首成员 · HbO 实线 / HbR 虚线",
        xlabel="相对 Hb 模式起点 (s)",
        ylabel="相对 Hb",
    )
    trace(
        ax[2],
        np.c_[
            d.wave(1, e=e, site=s).reshape(-1, 2)[:, 0],
            d.wave(1, "S", e, s).reshape(-1, 2)[:, 0],
            d.wave(1, "O", e, s).reshape(-1, 2)[:, 0],
        ],
        10,
        ["HbO", "S", "O"],
        start=-5,
        unit="相对 Hb",
    )
    z = np.load(d.folder / f"native_{e}_1.npz")
    t = int(q.hb_slot)
    head(
        ax[3],
        z["xy"],
        np.where(z["valid"][:, t], d.maps[2][z["ids"][0, :, t]], np.nan),
        "Hb 起点族号",
        vmin=0,
        vmax=7,
    )
    wave = probe["wave1"].reshape(-1, 2)[:, 0] * d.scale[e, 1, s]
    pred = probe["completion1"].reshape(-1, 2)[:, 0] * d.scale[e, 1, s]
    trace(ax[4], np.c_[wave, pred], 10, ["实测 HbO", "整数解码"], start=-5, unit="相对 Hb")
    ax[4].axvspan(5, 17, alpha=0.15)
    for k, label in zip(("true", "wrong", "reverse"), ("真实", "同条件错配", "源反序")):
        ax[5].plot(g.subject, g[k], marker="o", label=label)
    ax[5].tick_params(axis="x", rotation=25)
    ax[5].legend(fontsize=7)
    ax[5].set(ylabel="每次机会的命中率", title="所有开发被试，含未命中者")
    page(
        "card",
        "模式卡｜心算 SS 候选的证据能连到哪一层",
        f"训练选定 {names[0]}→{names[1]} 的 EEG-S {a}→{b} 与 Hb-S {c}→{h}，Hb 晚 {2*(q.hb_slot-q.eeg_slot)} 秒。开发有 {len(members)} 次命中，分布于 {members.subject.nunique()} 人、{members.event_index.nunique()} 个事件。",
        f,
        f"种子 17，2 秒锚点／30 秒上下文。成员覆盖 {d.meta.loc[members.event_index,['subject','record']].drop_duplicates().shape[0]} 条被试记录；左上为首个记录样例，下中在同一位置遮蔽 Hb 后重新补全。右下是逐人命中率，无区间。该候选未通过双种子筛选。",
        row.id,
    )


def verdict(d, page):
    f, ax = fig(1, 2)
    work = pd.read_csv(native.OUT / "evaluation_v1/person_seed.csv")
    for i, (ds, g) in enumerate(work.groupby("dataset")):
        t = g.groupby("person").gain.mean()
        ax[0].scatter(t, np.arange(len(t)) + i * 5, label=ds, color=COL[i])
        for j, (p, v) in enumerate(t.items()):
            ax[0].annotate(p, (v, j + i * 5), xytext=(2, 3), textcoords="offset points", fontsize=7)
    ax[0].axvline(0, color=".4", ls="--")
    ax[0].set(xlabel="无跨模态消息减完整模型 (bit/ID)", yticks=[], title="同一人先平均两种子")
    ax[0].legend(fontsize=7)
    vals = d.summary["family_training_alignment"]
    ax[1].bar(BRANCH, [v["train_agreement"] for v in vals], color=COL)
    ax[1].set(ylabel="训练格子的一致比例", ylim=(0, 1), title="八族跨种子的最优一对一对应")
    ci = d.cross["bootstrap"]["pooled_people_ci95"]
    page(
        "verdict",
        "词序证据强于四路径模式的跨人复现",
        "心算 Hb-S 的真实词对覆盖率 51.49%，重排 20.73%；Hb-O 为 47.16% 与 17.18%。全通道模型对掩码词的平均分数变化较小，且两数据集方向相反。",
        f,
        f"完整模型 {d.cross['full_bits']:.4f}、去跨模态 {d.cross['no_cross_bits']:.4f} bit/ID，差 {d.cross['gain_bits']:+.4f}；9 人中 5 人为正，按人重采样的 95% 区间 [{ci[0]:+.4f}, {ci[1]:+.4f}]。后续优先复核相同 Hb 词序的双斜率是否跨人一致。",
        "all_channel_span/20261127_v1/evaluation_v1 · exact_bigram_people.csv",
    )


def render(replay, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError("choose a fresh report version")
    d = Evidence(replay)
    output.mkdir(parents=True, exist_ok=False)
    report = Report(output, heading="生理词义与序列图谱　　2026 年 11 月 30 日")
    inventory = []

    def page(key, title, lead, f, caption, source):
        source = str(source)
        report.page(key, key + "　" + title, lead, f, caption, "公开训练／开发面板　｜　证据　" + source)
        inventory.append(dict(view=key, title=title, result=lead, definition=caption, evidence=source))
        print(key, title, flush=True)

    summary(d, page)
    tokens(d, page)
    geometry(d, page)
    components(d, page)
    sequences(d, page)
    pop = NativePopulation(d)
    spatial(d, page, pop)
    coupling(d, page, pop)
    reader(d, page)
    card(d, page, output)
    checks(d, page, output)
    phenotype(d, page, output)
    population(d, page, pop, output)
    verdict(d, page)
    expected = [f"{c}{j}" for c, n in zip("ABCDEFG", [8, 6, 6, 6, 6, 8, 8]) for j in range(1, n + 1)]
    if [x["view"] for x in inventory if x["view"] in expected] != expected:
        raise ValueError("incomplete or reordered 48-view atlas")
    report.finish()
    d.ledger(output)
    pd.DataFrame(inventory).to_csv(output / "views.csv", index=False)
    return inventory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, default=DEFAULT / "replay")
    p.add_argument("--output", type=Path, default=DEFAULT / "report")
    args = p.parse_args()
    render(args.replay, args.output)
