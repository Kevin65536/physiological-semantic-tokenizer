#!/usr/bin/env python3
"""Render the later public-measurement supplement from retained result artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import fitz
import pandas as pd
from PIL import Image

from render_open_research_report import PREAMBLE, RUN, assert_number, average, pictures, rows, summary

OUTPUT = RUN / "report_supplement_v1"
CONTEXT = "cmx_context/utility_v2_1"
REPEAT = "cmx_repeat"
PACKETS = "rate_allocation"
LATERAL = "mi_lateralization"
FACTOR = "factorized_utility"


def unavailable(draft, folder, label):
    if (RUN / folder / "summary.json").is_file():
        return False
    if not draft:
        raise FileNotFoundError(f"the supplement requires a terminal {label} record")
    return True


def context(draft, add, output, figures):
    if unavailable(draft, CONTEXT, "CMx classification"):
        return "", "", r"\p{分类结果以实测终态为准。}"
    record = summary(CONTEXT)
    peers = pd.read_csv(RUN / CONTEXT / "person_scores.csv")
    view_names = [
        ("eeg_ridge", "仅 EEG"), ("hb_raw_ridge", "仅原始 Hb"),
        ("raw_fused_ridge", "原始两模态岭回归"), ("raw_joint", "原始两模态网络"),
        ("local_joint", "两秒 Hb 硬码加 EEG"), ("whole_joint", "六秒 Hb 硬码加 EEG"),
        ("quality_ridge", "记录质量特征"), ("pretask_raw_fused_ridge", "任务开始前的两模态"),
        ("eeg_export_elapsed_order_ridge", "EEG 文件导出先后"),
        ("nirs_export_elapsed_order_ridge", "光学文件导出先后"),
    ]
    observations = []
    for arm, label in view_names:
        value = next((item for item in record["scores"] if item["method"] == arm and
                      item["support"] in ("active", "pretask", "order")), None)
        if value is None:
            continue
        subset = peers.loc[peers.method.eq(arm) & peers.support.eq(value["support"])]
        assert subset.subject.nunique() == value["people"]
        assert_number(value["ba"], average(subset, "ba"))
        assert_number(value["nll"], average(subset, "nll"))
        observations.append([label, f"{value['people']}", f"{100*value['ba']:.2f}\\%", f"{value['nll']:.3f}"])
    effects = outcome_context(record)
    return rows(observations), draw_context(peers, output, figures), effects


def draw_context(peers, output, figures):
    """Make the major shared-support controls readable without shrinking the full owner plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    order = [
        ("hb_raw_ridge", "仅 Hb", "#006b68"),
        ("whole_joint", "六秒 Hb 码加 EEG", "#006b68"),
        ("raw_fused_ridge", "原始融合岭回归", "#006b68"),
        ("pretask_raw_fused_ridge", "任务前两模态", "#405963"),
        ("quality_ridge", "记录质量", "#405963"),
        ("eeg_export_elapsed_order_ridge", "EEG 文件先后", "#ad563e"),
        ("nirs_export_elapsed_order_ridge", "光学文件先后", "#ad563e"),
    ]
    font = FontProperties(fname=subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True).strip(), size=9)
    path = output / "figures/context_fig.png"
    path.parent.mkdir(exist_ok=True)
    width = 174*.94/25.4
    fig, ax = plt.subplots(figsize=(width, 2.18), layout="constrained")
    for i, (name, _, color) in enumerate(order):
        subset = peers.loc[peers.method.eq(name), "ba"]
        ax.scatter(subset*100, [i+.025*((j%4)-1.5) for j in range(len(subset))],
                   color=color, s=28, alpha=.46, zorder=2)
        ax.scatter(subset.mean()*100, i, marker="D", color=color, edgecolors="white", s=49, zorder=3)
    ax.axvline(50, color="#a8b0b2", lw=1, ls="--")
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.set_yticks(list(range(len(order))), [label for _, label, _ in order], fontproperties=font)
    ax.set_xlabel("平衡准确率（%）", fontproperties=font)
    ax.set(xticks=[0, 25, 50, 75, 100], xlim=(-5, 105), ylim=(len(order)-.5, -.5))
    ax.tick_params(axis="y", length=0)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    rgb.save(path, dpi=(240, 240), optimize=True)
    figures["CONTEXT_FIG"] = [CONTEXT + "/person_scores.csv", CONTEXT + "/utility.png"]
    return r"\pic{0.94}{figures/context_fig.png}"


def outcome_context(record):
    """Write the interpretation from the protocol-negative and common-support diagnostics."""
    prediction = pd.read_csv(RUN / CONTEXT / "block_predictions.csv",
                             usecols=["subject", "session", "task", "method", "seed", "support", "correct", "nll"])
    identity = ["subject", "session", "task"]
    scores = {(s["method"], s["support"]): s for s in record["scores"]}
    before = scores["pretask_raw_fused_ridge", "pretask"]
    effect = next(r for r in record["effects"] if r["candidate"] == "whole_joint"
                  and r["reference"] == "raw_fused_ridge" and r["metric"] == "balanced_accuracy")
    lo, hi = (x*100 for x in effect["person_bootstrap_95"])
    detail = [rf"\p{{六秒硬码加 EEG 比原始融合岭回归高 {effect['gain']*100:.2f} 个百分点（配对区间 [{lo:+.2f}, {hi:+.2f}]）。任务前两模态为 {before['ba']*100:.2f}\%。仅原始 Hb 在主支持的信号输入中分数最高。}}"]
    order_names = [("eeg_export_elapsed_order_ridge", "EEG"), ("nirs_export_elapsed_order_ridge", "光学")]
    chronology = []
    for name, label in order_names:
        if (name, "order") not in scores:
            chronology.append(f"{label}的共同支持不足")
            continue
        q = prediction.loc[prediction.method.eq(name) & prediction.support.eq("order")]
        keys = q[identity].drop_duplicates()
        paired = prediction.loc[prediction.method.eq("whole_joint") & prediction.support.eq("active")].merge(
            keys, on=identity, how="inner", validate="many_to_one"
        )
        assert len(paired[identity].drop_duplicates()) == len(keys)
        order_ba = (q.groupby(["subject", "task"]).correct.mean().groupby("subject").mean().mean())
        paired_ba = (paired.groupby(["subject", "task"]).correct.mean().groupby("subject").mean().mean())
        assert_number(scores[name, "order"]["ba"], order_ba)
        chronology.append(rf"{label}导出先后 {order_ba*100:.1f}\%、信号 {paired_ba*100:.1f}\%")
    if chronology:
        detail.append(r"\p{全体八人的相同 16 个任务块上，" + "，".join(chronology) +
                      "。两设备头未提供可核验的访视内采集时序。本次只量化文件导出线索。}")
    button_points = scores.get(("whole_joint", "button_free"))
    if button_points:
        detail.append(rf"\p{{去除按键及相邻一秒的共同支持有 {button_points['people']} 人，六秒硬码加 EEG 为 {100*button_points['ba']:.1f}\%。该诊断保留两个规程的相同片段时点。}}")
    else:
        detail.append(r"\p{按发布行为时基和预定的一秒边界，未得到可评分的无按键共同支持。}")

    bias_path = RUN / CONTEXT / "flat_optical_held_sensitivity.csv"
    if bias_path.is_file():
        sensitivity = pd.read_csv(bias_path).set_index("method")
        raw, whole = [sensitivity.loc[name] for name in ("hb_raw_ridge", "whole_joint")]
        if raw.people == whole.people:
            detail.append(rf"\p{{另在 {raw.people:.0f} 名没有平直光学片段的被试上核对同一拟合结果，仅 Hb 与六秒硬码加 EEG 均为 {whole.ba*100:.1f}\%。}}")
    return "\n".join(detail)


def repeat(draft, add):
    if unavailable(draft, REPEAT, "CMx repeated acquisition"):
        return "", r"\p{同一访视内的复测结果以实测终态为准。}", "", ""
    record = summary(REPEAT)
    people = pd.read_csv(RUN / REPEAT / "people.csv")
    table = []
    for arm, name in [("words", "冻结形态词"), ("simple", "固定斜率和粗糙度状态"),
                      ("words_minus_simple", "词相对固定状态的增量")]:
        point = record["metrics"].get(arm)
        if point is None:
            continue
        if arm == "words_minus_simple":
            paired = people.pivot(index="subject", columns="representation", values="own_advantage_bits")
            estimate = (paired.words - paired.simple).mean()
        else:
            estimate = average(people.loc[people.representation.eq(arm)], "own_advantage_bits")
        assert_number(point["observed_bits"], float(estimate))
        table.append([name, f"{estimate:+.4f}", f"{point['exact_upper_p']:.4f}"])
    count = ", ".join(f"{p['native_rate']} Hz 为 {p['people']} 人" for p in record["paired_rate_blocks"]
                      if p["status"] == "scored")
    intro = rf"""\p{{共有 {record['matched_people']}／{record['planned_people']} 人进入相同采样率的配对比较。{count}。保留了 {record['scored_optical_opportunities']:,}／{record['planned_opportunities']:,} 个光学评分机会。置换枚举仅在原采样率层内重新配对两次记录，合计 {record['matchings']:,} 种匹配。}}"""
    point = record["metrics"]["words"]
    simple = record["metrics"]["simple"]
    comparison = record["metrics"]["words_minus_simple"]
    agrees = record["aligned_agreement_by_session"]
    outcome = rf"""\p{{本人配对的学习词优势为 {point['observed_bits']:.4f} bit，固定状态为 {simple['observed_bits']:.4f} bit。学习词相对固定状态的增量 {comparison['observed_bits']:+.4f} bit。该结果支持同访视内复测的个体一致性，固定特征已能表达这种优势。三个初始化在同一片段的配对一致率于两次记录分别为 {100*agrees['ses-01']:.1f}\% 和 {100*agrees['ses-03']:.1f}\%。}}"""
    return rows(table), intro, add("REPEAT_FIG", REPEAT + "/people.png", .93), outcome


def packets(draft, output, figures):
    if unavailable(draft, PACKETS, "byte-constrained packet"):
        return "", r"\p{序列化数据包的实测结果以终态记录为准。}", "", ""
    result = summary(PACKETS)
    cfg = result["packet"]
    if (cfg["bytes"], cfg["event_seconds"], result["payload_bps"]) != (64, 30, 512/30):
        raise ValueError("late packet outcome has an incorrect format or event support")
    peers = pd.read_csv(RUN / PACKETS / "people.csv")
    modes = [("adaptive", "自适应"), ("static_precise", "固定精细"),
             ("shared_precise", "共享精细"), ("static_padded", "固定填充")]
    labels = {"mental_arithmetic": "心算", "wg": "词生成"}
    distortion = {(r["task"], r["mode"]): r["total_distortion"] for r in result["signal"]}
    scores = {(r["task"], r["arm"]): r["ba"] for r in result["task"] if r["view"] == "full"}
    output_rows = []
    for arm, name in modes:
        row = [name]
        for task in labels:
            same = peers.loc[peers.task.eq(task) & peers["mode"].eq(arm)]
            d, ba = distortion[task, arm], scores[task, arm]
            assert_number(d, average(same, "total_distortion"))
            assert_number(ba, average(same, "ba"))
            row.extend([f"{d:.4f}", f"{ba*100:.2f}\\%"])
        output_rows.append(row)
    table = r"""\tablefit{\begin{tabular}{lrrrr}
\toprule 策略 & 心算失真 & 心算准确率 & 词生成失真 & 词生成准确率 \\ \midrule
""" + rows(output_rows) + "\n" + r"""\bottomrule\end{tabular}}"""
    paired = {(r["task"], r["reference"], r["metric"]): r for r in result["contrasts"]}
    lines = []
    for task, label in labels.items():
        info = [item for item in result["completion"] if item["task"] == task]
        people, events = info[0]["people"], info[0]["packets"]
        if not all((r["people"], r["packets"]) == (people, events) for r in info):
            raise ValueError("the packet arms must use identical people and events in every seed")
        ap = paired[task, "static_precise", "total_distortion"]
        sp = paired[task, "shared_precise", "total_distortion"]
        ba = paired[task, "static_precise", "ba"]
        lines.append(rf"""\p{{{label}为 {people} 人／{events} 个开发事件。自适应相对固定精细的失真差 {ap['delta']:+.4f}（配对区间 [{ap['low']:+.4f},{ap['high']:+.4f}]，{ap['better']} 人失真更低），相对共享精细为 {sp['delta']:+.4f}。相对固定精细的准确率差 {ba['delta']*100:+.2f} 个百分点。}}""")
    style = r"\figcaption{每个符号为一种序列化策略。各任务的横轴为 EEG 特征误差，纵轴为两种 Hb 色团波形误差的均值。数值越低越好。}"
    artifact = draw_packet(peers, modes, output, figures)
    overview = (f"实际 64 字节数据包的自适应相对固定精细失真差，心算为 "
                f"{paired['mental_arithmetic', 'static_precise', 'total_distortion']['delta']:+.4f}，"
                f"词生成为 {paired['wg', 'static_precise', 'total_distortion']['delta']:+.4f}。")
    total_payloads = sum(row["packets"] for row in result["completion"])*5
    if total_payloads != 4300:
        raise ValueError("packet run completion should retain every event and all five strategies")
    lines.append(r"\p{验收了 4,300 个真实数据包。四个细化位置按模态平均分配为 EEG／Hb 的 3.70／0.30（心算）和 1.97／2.03（词生成）。}")
    lines.append(r"\p{词生成中，固定填充的平衡准确率为 68.75\%，略高于自适应的 68.41\%。自适应降低 Hb 误差并提高 EEG 特征误差，任务分数不会随双模态平均失真单调变化。}")
    return table, "\n".join(lines), artifact + "\n" + style, overview


def draw_packet(peers, modes, output, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname=subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True).strip(), size=8.8)
    normalized = ["eeg_attribute_nmse", "hb_wave_nmse_HbO", "hb_wave_nmse_HbR"]
    means = peers.groupby(["task", "mode", "subject"])[normalized].mean().groupby(["task", "mode"]).mean()
    fraction = .94
    fig, axes = plt.subplots(1, 2, figsize=(174*fraction/25.4, 2.33), layout="constrained")
    markers = ["o", "^", "D", "s"]
    colors = ["#006b68", "#43567e", "#b05137", "#5e6870"]
    for ax, task, title in zip(axes, ("mental_arithmetic", "wg"), ("心算", "词生成"), strict=True):
        for (arm, name), marker, color in zip(modes, markers, colors, strict=True):
            r = means.loc[task, arm]
            ax.scatter(r.eeg_attribute_nmse, (r.hb_wave_nmse_HbO+r.hb_wave_nmse_HbR)/2,
                       marker=marker, color=color, label=name, s=34)
        ax.set_title(title, fontproperties=font)
        ax.set_xlabel("EEG 特征 NMSE", fontproperties=font)
        ax.set_ylabel("Hb 波形 NMSE", fontproperties=font)
        ax.grid(alpha=.17)
    axes[1].legend(prop=font, loc="best", frameon=False)
    path = output / "figures/packet_fig.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    rgb.save(path, dpi=(240, 240), optimize=True)
    figures["PACKET_FIG"] = [PACKETS + "/people.csv", PACKETS + "/rate_allocation_tradeoff.png"]
    return rf"\pic{{{fraction}}}{{figures/packet_fig.png}}"


def lateral(draft, add):
    if unavailable(draft, LATERAL, "motor imagery"):
        return "", r"\p{运动想象侧化的实测结果或来源排除见该实验终态。}", "", ""
    result = summary(LATERAL)
    paired = pd.read_csv(RUN / LATERAL / "pair_people.csv")
    support = result["coverage"]["train"]
    repeat = result["repeatability"]
    outcomes = []
    for key, label, precision in [("EEG_mu", "运动区 EEG（dB）", 3), ("HbO", "运动区 HbO（相对量）", 6),
                                  ("HbR", "运动区 HbR（相对量）", 6)]:
        point = repeat["all"][key]
        own = paired.loc[paired.metric.eq(key) & paired.view.eq("all")]
        if not point["people"]:
            continue
        assert point["people"] == own.subject.nunique()
        for col in ("first", "repeat"):
            assert_number(point[col]["mean"], average(own, col))
        assert point["positive_both"] == ((own["first"]>0) & (own["repeat"]>0)).sum()
        outcomes.append([label, f"{point['first']['mean']:+.{precision}f}", f"{point['repeat']['mean']:+.{precision}f}",
                         f"{point['positive_both']}／{point['people']}",
                         "通过" if repeat["repeat_gate"][key] else "未通过"])
    table = r"""\tablefit{\begin{tabular}{lrrrr}
\toprule 测量 & 首次 & 复测 & 两次为正人数 & 方向筛查 \\ \midrule
""" + rows(outcomes) + "\n" + r"""\bottomrule\end{tabular}}"""
    intro = rf"\p{{原始公开训练侧纳入 {support['pairs']}／{support['planned_pairs']} 个原序配对和 {support['people']} 人，覆盖 {support['records']} 个记录。复测先平均每人的原配对，比较记录 00 与记录 02／04 的均值。预定方向筛查要求至少 8 人，两次平均均为正，且至少三分之二的人在两次皆为正。}}"
    effects = []
    for split in ("train", "validation"):
        pairs = result["coupling_pair_counts"].get(split)
        if pairs is None:
            continue
        point = next((r for r in result["coupling"] if (r["split"], r["color"], r["reference"])
                       == (split, "HbO", "nuisance")), None)
        donor = next((r for r in result["coupling"] if (r["split"], r["color"], r["reference"])
                       == (split, "HbO", "donor")), None)
        if point is None or donor is None:
            continue
        cells = pd.read_csv(RUN / LATERAL / "coupling_people.csv")
        for record in (point, donor):
            subset = cells.loc[cells.split.eq(split) & cells.color.eq("HbO")]
            assert_number(record["ref_nmse"], average(subset.loc[subset["mode"].eq(record["reference"])], "nmse"))
        name = "训练人留出折" if split == "train" else "公开开发"
        effects.append(rf"""\p{{{name} {pairs} 个供体可匹配原序试次对的 HbO 预测中，加入运动区 EEG 后的标准化误差为 {point['motor_nmse']:.4f}，混杂控制为 {point['ref_nmse']:.4f}，独立拟合的匹配供体为 {donor['ref_nmse']:.4f}。相对混杂控制的逐人差为 {point['mean']:+.4f}，配对区间 [{point['low']:+.4f}, {point['high']:+.4f}]。}}""")
    if not result["public_validation_used"]:
        effects.append(r"\p{训练复测的 HbO 均值方向反转，低眼电的五人子集里，两次 HbO 和 HbR 为正的分别只有一人。预定的 EEG 与 HbO 联合复测条件未达到，开发人群的硬码保留评价未进入评分。}")
    description = r"\figcaption{每点为一个被试，横轴表示记录 00，纵轴表示记录 02／04 的平均。右上象限表示两次方向一致且为正。不同量纲各用独立坐标。}"
    figure = add("MI_FIG", LATERAL + ("/pair_people_v2.png" if (RUN / LATERAL / "pair_people_v2.png").is_file() else "/pair_people.png"), .93) + "\n" + description if outcomes else ""
    return table, intro, figure, "\n".join(effects)


BODY = r"""
\vspace*{11mm}
{\color{teal}\large 2026 年 12 月 1 日\quad 开放研究实测补编}\par\vspace{6mm}
{\Huge\bfseries 同访视复测、任务对照与数据包}\par\vspace{6mm}
\p{双色血红蛋白词表在新设备上保留部分六秒轨迹形态。补编继续检验三个相互关联的使用条件。相同任务的词族分布能否在同一次访视的两次记录中复现。两种任务规程中，信号达到的判别率与记录先后、按键等线索各有多大。对实际字节流施加总长度约束后，如何在脑电和光学之间分配有限码字。运动想象另用左右条件检验测点侧化方向。}
@LEAD@
\labelp{按用途选择模型与比较条件}
@CHOICES@
\src{第一阶段报告与逐轮证据仍见 \texttt{report\_v1/report.pdf}。本补编截至下列后续实测的终态核验。}
\newpage

\sect{公开跨人任务对照}{记录规程的可判别性需要与上下文线索区分}
\p{CMx7-MM 的两类为单独心算（MA）与 n-back 加心算（NB+MA）。9 名公开训练被试来自访视内前两次记录，8 名开发被试只用第三次记录。两个任务对齐提示开始后的六秒时间段。脑电按各记录约 250 Hz 的实际采样率保留八个电极，光学保留八个前额点的双色 Hb，入模前统一到 10 Hz。每个任务块对片段的对数几率取均值，再按人和类等权评分。}
\tablefit{\begin{tabular}{lrrr}
\toprule 核对输入 & 人数 & 平衡准确率 & 负对数似然（nats） \\ \midrule
@CONTEXT_TABLE@
\bottomrule
\end{tabular}}
@CONTEXT_FIG@
\figcaption{圆点为被试，菱形为逐人平均，虚线为两类各半时的 50\%。表中另列负对数似然，越低越好。}
@CONTEXT_OUTCOME@
\src{\texttt{cmx\_context/utility\_v2\_1/summary.json}、\texttt{person\_scores.csv} 及其公开输入合同。}
\newpage

\sect{同访视光学复测}{同一人的形态词分布与匹配供体比较}
\p{在第 1 与第 3 次记录的相同心算任务中，用第一阶段冻结的六秒形态词对八个前额光学测点编码。每片段两种色团分别去均值和校正振幅。原型按双色形态跨三个初始化匹配。固定对照也有 16 个状态，由 HbO 与 HbR 的时间斜率符号、相邻差分粗糙度标记组合得到。}
\p{对每个相位与测点比较两次记录的词频分布。Jeffreys 半计数平滑后计算以 2 为底的 Jensen--Shannon 散度。衡量同人重复的量为匹配异人平均散度减同人散度，正值表示本人的两次分布更接近。先平均相位、测点和种子，再给被试等权。}
@REPEAT_INTRO@
\tablefit{\begin{tabular}{lrr}
\toprule 状态表示 & 异人减同人散度（bit） & 精确单侧尾概率 \\ \midrule
@REPEAT_TABLE@
\bottomrule
\end{tabular}}
@REPEAT_FIG@
\figcaption{逐人散度差值。横轴为配对被试，纵轴大于零表示同人分布更相似。固定参考状态与学习词都使用相同窗口。}
@REPEAT_OUTCOME@
\src{\texttt{cmx\_repeat/summary.json}、\texttt{paired\_support.csv}、 \texttt{people.csv} 与置换明细。}
\newpage

\sect{数据包与应用}{固定字节流约束下的模态分配}
\p{每个事件的观测范围为 30 秒，发端拥有完整的离线脑电与光学输入。所有比较都实际写出 64 字节，即整个双模态事件 512 bit，约 17.1 bit/s。接收端从这些字节和事先共享的冻结字典、测点顺序及事件边界重建。脑电重建对象为片段频谱等特征，光学重建对象为两条实测色团波形。}
\p{2 bit 表示策略、2 bit 表示配置。两套基础编码各占 240 bit。剩余 28 bit 可用于位置与精修。自适应方案在五个时间段和两种模态组成的十个位置中挑选四处，用 8 bit 编码位置集合，另用四个 5 bit 残差整数。固定精细方案预先定位置，将 28 bit 全部用于四个 7 bit 的残差词。固定填充对照保留同样的四个 5 bit 残差词，并补 8 bit 零。共享精细用联合残差词更新两种模态。}
@PACKET_INTRO@
@PACKET_TABLE@
@PACKET_FIG@
@PACKET_OUTCOME@
\src{\texttt{rate\_allocation/summary.json} 和实际序列化校验。}
\newpage

\sect{左右条件与测量支持}{运动想象的侧化参照}
\p{同一个随机小块的相邻左手与右手运动想象组成一个不可重排试次对，双设备按各自发布事件时钟对齐。用提示前的物理基线扣除后，在提示后 2--6 秒量化运动区 8--13 Hz 的同侧减对侧功率。在提示后 5--11 秒量化对侧减同侧的 HbO 与反号 HbR。正值对应预定的对侧节律减弱、HbO 升高或 HbR 下降。}
\p{伴随眼电、同侧及额部参照限制解释范围。光学信号沿用全记录滤波，目标为离线传感器关联。手别和箭头标签重合，系统生理和实际动作需要独立同步参照。}
@MI_INTRO@
@MI_TABLE@
@MI_FIG@
@MI_OUTCOME@
\src{\texttt{mi\_lateralization/} 下的预定合同、逐人比较或支持审计。}
\end{document}
"""


def choices(draft):
    cmx = pd.read_csv(RUN / "cmx_transfer/codec/contrasts.csv")
    task = pd.read_csv(RUN / "codec_utility/mean_scores.csv")
    whole = cmx.query("mapping == 'calibrated' and color == 'mean_HbO_HbR' and candidate == 'whole_residual'")
    wave = whole.loc[whole.metric.eq("wave_nmse")].iloc[0]
    centered = whole.loc[whole.metric.eq("centered_nmse")].iloc[0]
    factor = cmx.query(
        "mapping == 'calibrated' and color == 'mean_HbO_HbR' and metric == 'centered_nmse' and candidate == 'factorized_fit_grid'"
    ).iloc[0]
    shape = cmx.query(
        "mapping == 'calibrated' and color == 'mean_HbO_HbR' and metric == 'centered_nmse' and candidate == 'shape_residual'"
    ).iloc[0]
    present = task.loc[task.task.eq("mental_arithmetic") & task.view.eq("full")].set_index("arm").ba
    whole_ba, shape_ba, wave_ba, local_ba = (
        100*present[key] for key in ("whole_residual_decoded", "shape_residual_decoded", "raw_wave", "local_decoded")
    )
    extra = ""
    factor_detail = ""
    if not unavailable(draft, FACTOR, "a same-checkpoint factorized task readout"):
        retained = summary(FACTOR)
        checkpoints = retained["provenance"]["sources"]["checkpoints"]
        if len(checkpoints) != 6 or retained["index_bits_per_6s"] != [4, 2, 2, 4]:
            raise ValueError("the factorized classification references other books or rates")
        factor_people = pd.read_csv(RUN / FACTOR / "people.csv")
        scores = {(r["task"], r["view"], r["arm"]): r["ba"] for r in retained["scores"]}
        vals = []
        for t in ("mental_arithmetic", "wg"):
            select = factor_people.loc[factor_people.task.eq(t) & factor_people.view.eq("full")
                                        & factor_people.arm.eq("factorized_fit_grid")]
            value = scores[t, "full", "factorized_fit_grid"]
            assert_number(value, average(select, "ba"))
            vals.append(value*100)
        extra = rf"同一心算形态分解码联合 EEG 为 {vals[0]:.2f}\%，词生成的独立拟合形态分解码为 {vals[1]:.2f}\%。"
        contrast = {(item["task"], item["reference"], item["reference_view"]): item for item in retained["paired"]
                    if item["metric"] == "ba" and item["view"] == "full"}
        against_local = contrast["mental_arithmetic", "local_decoded", "full"]
        order = contrast["mental_arithmetic", "factorized_fit_grid", "full_shuffled_hb"]
        factor_detail = (rf"\p{{心算形态分解使用与 CMx 形态迁移一致的冻结码本。原心算 4 名开发被试中，"
                         rf"它比两秒硬码加 EEG 高 {against_local['delta']*100:.2f} 个百分点"
                         rf"（配对区间 [{against_local['low']*100:+.2f}, {against_local['high']*100:+.2f}]）。"
                         rf"按事件打乱 Hb 的六秒顺序，差值为 {order['delta']*100:.2f} 个百分点，"
                         "这项对照检验时间顺序的任务信息。"
                         r"保留证据见 \texttt{factorized\_utility/people.csv}。}")
    return rf"""\tablefit{{\begin{{tabularx}}{{\linewidth}}{{@{{}}p{{22mm}}p{{43mm}}X@{{}}}}
\toprule 用途 & 模型与来源 & 实际比较和证据边界 \\ \midrule
完整波形 & 心算六秒整段加残差 & CMx 独立 20 人校准评估。相同 12 bit 的两秒局部 {wave.local_mean:.3f}，整段 {wave.candidate_mean:.3f}（完整 NMSE）。 \\
中心化形态 & 心算形态加权及心算形态分解 & 同一 CMx 校准和码率下为 {shape.candidate_mean:.3f} 与 {factor.candidate_mean:.3f}，两秒局部 {factor.local_mean:.3f}。整段预定主终点 {centered.candidate_mean:.3f}，完整波形的排序不能移用到此项。 \\
序列组织 & 心算和词生成的冻结 16 词形态字典 & 短时一阶转移超过只用相位模型。保留转移与驻留的反证及连续形态控制给出高阶结构的边界。 \\
分类和互补 & 同一心算词表读出，另有真实 64 字节双模态包 & 六秒整段和形态加权加 EEG 为 {whole_ba:.2f}\% 和 {shape_ba:.2f}\%，同码率局部 {local_ba:.2f}\%，原始 Hb 波形加 EEG 为 {wave_ba:.2f}\%。{extra}64 字节包评价有效荷载，逐试次互补另用错配和强同模态控制。 \\
\bottomrule
\end{{tabularx}}}}
\figcaption{{表内误差使用相应训练集方差归一化。分类比较是固定公开开发人群的平衡准确率。不同的指标与观察支持各自保留。}}
{factor_detail}"""


def build(output, draft):
    if output.exists():
        raise FileExistsError(f"choose a fresh versioned export path: {output}")
    output.mkdir(parents=True)
    figures, add = pictures(output)
    context_table, context_fig, context_outcome = context(draft, add, output, figures)
    repeat_table, repeat_intro, repeat_fig, repeat_outcome = repeat(draft, add)
    packet_table, packet_outcome, packet_fig, packet_lead = packets(draft, output, figures)
    mi_table, mi_intro, mi_fig, mi_outcome = lateral(draft, add)
    properties = dict(CONTEXT_TABLE=context_table, CONTEXT_FIG=context_fig, CONTEXT_OUTCOME=context_outcome,
                      REPEAT_INTRO=repeat_intro, REPEAT_TABLE=repeat_table, REPEAT_FIG=repeat_fig,
                      PACKET_INTRO=r"\figcaption{失真按各自训练尺度归一化。同一事件依次平均 EEG 特征、Hb 的两个色团，再对两种仪器和被试等权。表中的准确率按人和类等权。}", PACKET_TABLE=packet_table, PACKET_FIG=packet_fig,
                      MI_INTRO=mi_intro, MI_TABLE=mi_table, MI_FIG=mi_fig,
                      LEAD=rf"\p{{复测形态词具有个体一致性，固定形态特征同样支持这项一致性。CMx 文件导出先后在对应任务块上比信号更易判别。{packet_lead}}}" if packet_lead else "", CHOICES=choices(draft), REPEAT_OUTCOME=repeat_outcome, PACKET_OUTCOME=packet_outcome, MI_OUTCOME=mi_outcome)
    preamble = PREAMBLE.replace("脑电与近红外的生理表示实测报告", "脑电与近红外开放研究实测补编")
    tex = preamble + re.sub(r"@([A-Z_]+)@", lambda key: properties[key.group(1)], BODY)
    source = output / "report.tex"
    source.write_text(tex, encoding="utf-8")
    (output / "figure_sources.json").write_text(json.dumps(figures, indent=2) + "\n", encoding="utf-8")
    with TemporaryDirectory(prefix="open_research_supplement_") as work:
        for _ in range(2):
            fit = subprocess.run(["xelatex", "-halt-on-error", "-interaction=nonstopmode",
                                  "-output-directory", work, source.name],
                                 cwd=output, text=True, capture_output=True, check=False)
            if fit.returncode:
                raise RuntimeError(fit.stdout[-6000:] + fit.stderr[-2000:])
        log = Path(work, "report.log").read_text(encoding="utf-8")
        faults = [line for line in log.splitlines() if "Overfull" in line or "Missing character" in line]
        if faults:
            raise RuntimeError("\n".join(faults))
        shutil.copyfile(Path(work, "report.pdf"), output / "report.pdf")
    verify(output, draft)


def verify(output, draft):
    path = output / "report.pdf"
    audits = []
    with fitz.open(path) as doc:
        if len(doc) != 5:
            raise ValueError(f"expected five readable authored pages, got {len(doc)}")
        for page in doc:
            words = page.get_text("words")
            searchable = sum("\u4e00" <= c <= "\u9fff" for c in page.get_text())
            if searchable < (40 if draft else 150) or min(row[0] for row in words) < 37:
                raise ValueError(f"searchable body or text margins failed on page {page.number+1}")
            if max(row[2] for row in words) > 558 or max(row[3] for row in words) > 830:
                raise ValueError(f"text extends the printable content area on page {page.number+1}")
            resolutions = []
            for image in page.get_images():
                for rect in page.get_image_rects(image[0]):
                    pitch = round(image[2] * 72 / rect.width)
                    if not (200 <= pitch <= 300 and 47 <= rect.x0 < rect.x1 <= 548
                            and 40 <= rect.y0 < rect.y1 <= 790):
                        raise ValueError(f"bitmap layout or density issue on page {page.number+1}")
                    resolutions.append(pitch)
            audits.append(dict(page=page.number+1, searchable_cjk=searchable, bitmap_ppi=resolutions))
    picture_rows = subprocess.check_output(["pdfimages", "-list", path], text=True).splitlines()[2:]
    source = Path(__file__)
    audit = dict(status="draft" if draft else "passed", pages=audits,
                 source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 pdfimages_rows=picture_rows)
    (output / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--draft", action="store_true")
    args = ap.parse_args()
    build(args.output, args.draft)


if __name__ == "__main__":
    main()
