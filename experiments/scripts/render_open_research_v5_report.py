#!/usr/bin/env python3
"""Render the v5 first-stage report from completed public evidence."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import fitz
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from render_open_research_report import PREAMBLE, assert_number, rows

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5"
OUTPUT = RUN / "report_first_stage_v1"
DPI = 240
FIGURE_WIDTH_IN = 174 / 25.4
METHODS = {
    "history": "光学历史",
    "history_capacity": "同宽光学历史",
    "donor": "训练时使用供体 EEG",
    "wrong_geometry": "后部 EEG",
    "early_donor_test": "评分时置换 EEG",
    "early_reverse_test": "评分时倒转 EEG",
}
COLORS = ["HbO", "HbR"]


def evidence(path):
    return json.loads((RUN / path).read_text(encoding="utf-8"))


def export_dlr_aggregate():
    result, check = evidence("dlr_coupling/summary.json"), evidence("dlr_coupling/verification.json")
    people = pd.read_csv(RUN / "dlr_coupling/people.csv", dtype={"subject": str})
    effects = pd.read_csv(RUN / "dlr_coupling/paired_contrasts.csv")
    if (result["status"], check["status"], result["primary_support_nonzero_specificity"]) != (
        "completed", "passed", False
    ):
        raise ValueError("DLR result is not the verified first-stage experiment")
    if check["summary_sha256"] != digest(RUN / "dlr_coupling/summary.json"):
        raise ValueError("DLR result and verification identities disagree")
    if len(people) != check["scores_replayed"] or len(effects) != check["contrasts_replayed"]:
        raise ValueError("DLR replay tables have different support")
    common = people.loc[(people.scope == "primary") & (people.channel == "S1-D1") &
                        (people.analysis == "raw_long") & (people.method == "early")]
    if (int(common.events.sum()), common.subject.nunique()) != (
        result["primary_matched_scored_events"], result["primary_scored_people"]
    ):
        raise ValueError("DLR person and episode units disagree")
    deltas = {}
    for group, items in effects.query("selection == 'pooled'").groupby(["scope", "analysis"]):
        scope, target = group
        select = people[(people.scope == scope) & (people.analysis == target)]
        means = select.groupby(["subject", "method"]).nmse.mean().unstack()
        for rr in items.itertuples():
            paired = means[rr.reference] - means["early"]
            assert_number(rr.mean_nmse_reduction, paired.mean())
            if paired.size != rr.people or int((paired > 0).sum()) != rr.n_positive:
                raise ValueError("DLR person counts for a comparison disagree")
        deltas[group] = means.mean().to_dict()
    lookup = effects.query("scope == 'primary' and analysis == 'raw_long' and selection == 'pooled'").set_index("reference")
    for row in result["primary_effects"]:
        for metric in ("mean_nmse_reduction", "low", "high"):
            assert_number(row[metric], lookup.loc[row["reference"], metric])
    support = pd.read_csv(RUN / "dlr_coupling/shared_event_window_support.csv")
    if (len(support) != result["qualified_recorded_events"] or
            int(support.complete_primary_support.sum()) != result["common_primary_waveforms"] or
            not (support.optical_record_available & support.full_support_within_block).all() or
            not support.eeg_valid.equals(support.complete_primary_support)):
        raise ValueError("DLR missing-episode counts or their measurement cause differ")
    selections = evidence("dlr_coupling/training_selection.json")
    groups = {goal: [item for item in selections if item["scope"] == "primary"
                     and item["method"] == "early" and item["analysis"] == goal]
              for goal in ("raw_long", "projected_long", "short", "pre_event")}
    if any(len(group) != 6 for group in groups.values()):
        raise ValueError("different number of path-fold selection cells")
    zeros = {name: sum(item["mixing"] == 0 for item in group) for name, group in groups.items()}
    if zeros != {"raw_long": 5, "projected_long": 5, "short": 6, "pre_event": 6}:
        raise ValueError("selected source weights differ from reported outcome")
    held_r2 = np.array([item["held_short_pre_event_r_squared"] for item in groups["projected_long"]])
    payload = dict(
        canonical_summary_sha256=check["summary_sha256"],
        verified_inputs_sha256={name: digest(RUN / "dlr_coupling" / name) for name in
                                ("people.csv", "paired_contrasts.csv", "training_selection.json",
                                 "shared_event_window_support.csv")},
        primary_means={target: deltas["primary", target] for target in ("raw_long", "projected_long")},
        planned_events=len(support), excluded_by_eeg_window=int((~support.eeg_valid).sum()),
        selected_zero_weight=zeros,
        held_projection_r2={c: [float(held_r2[:, i].min()), float(held_r2[:, i].max())]
                            for i, c in enumerate(COLORS)},
    )
    path = RUN / "dlr_coupling/report_aggregate.json"
    candidate = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.is_file():
        if path.read_text() != candidate:
            raise ValueError("retained DLR report calculation changed")
    else:
        path.write_text(candidate, encoding="utf-8")


def verify_dlr(sources):
    result, check, aggregate = sources["dlr"], sources["dlr_verify"], sources["dlr_aggregate"]
    if not (result["canonical_summary_sha256"] == check["summary_sha256"] ==
            aggregate["canonical_summary_sha256"]):
        raise ValueError("public DLR evidence projections differ from the verified result")
    contrasts_path = RUN / "dlr_coupling/paired_contrasts.csv"
    if aggregate["verified_inputs_sha256"]["paired_contrasts.csv"] != digest(contrasts_path):
        raise ValueError("published DLR contrasts differ from the independently aggregated version")
    stats = pd.read_csv(contrasts_path).query("selection == 'pooled'")
    tables = {key: values.set_index("reference") for key, values in stats.groupby(["scope", "analysis"])}
    for analysis, means in aggregate["primary_means"].items():
        for reference, row in tables["primary", analysis].iterrows():
            assert_number(row.mean_nmse_reduction, means[reference] - means["early"])
    return tables


def verify_mind(sources):
    record = sources["optical"]
    optical_rows = pd.read_csv(RUN / "mind/optical_audit_v5_1/aggregate.csv")
    if record["status"] != "completed" or len(optical_rows) != len(record["centered_vendor_comparison"]):
        raise ValueError("the optical audit is incomplete")
    optical_rows = optical_rows.set_index(["transform", "color"])
    for item in record["centered_vendor_comparison"]:
        row = optical_rows.loc[item["transform"], item["color"]]
        for key in ("pairs", "median_r", "vendor_slope_median", "mean_native_nmse"):
            assert_number(item[key], row[key])
    auxiliary = sources["curry"]
    trigger = sources["trigger"]
    if (trigger["prior_summary_sha256"] != auxiliary["canonical_summary_sha256"] or
            (auxiliary["status"], trigger["status"]) != ("completed", "completed") or
            trigger["direction_edges_verified"] != auxiliary["matched_direction_trials"] or
            trigger["earlier_literal_matches"] != auxiliary["trigger_code_matches"]):
        raise ValueError("native trigger and scalp audit do not reproduce the retained source")
    if sources["mind_failure"]["fitted_measured_models"] != 0:
        raise ValueError("the first pilot retained a fitted model unexpectedly")
    return optical_rows


def font():
    file = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True
    )
    return FontProperties(fname=file)


def place(fig, output, name, dependencies):
    path = Path("figures") / (name + ".png")
    fig.savefig(output / path, dpi=DPI, facecolor="white")
    plt.close(fig)
    with Image.open(output / path) as raster:
        if raster.width not in range(1640, 1650) or raster.height < 250:
            raise ValueError("PNG dimensions do not match report placement")
        opaque = raster.convert("RGB")
    opaque.save(output / path, dpi=(DPI, DPI), optimize=True)
    return dict(path=str(path), derived_from=dependencies, dpi=DPI)


def time_figure(output):
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 2.22), layout="constrained")
    f = font()
    bars = [
        (0, 2, 2.0, "#BC652C", "早期 EEG"),
        (-2, 0, 2.0, "#CBD3D6", "EEG 参照"),
        (-6, 0, 1.0, "#1B7874", "长、短光路历史"),
        (2.25, 10.25, 1.0, "#48618B", "未来 Hb 评分"),
    ]
    for left, right, y, color, label in bars:
        ax.barh(y, right - left, 0.42, left=left, color=color)
        ax.text((left + right) / 2, y, label, ha="center", va="center", fontproperties=f,
                color="black" if color == "#CBD3D6" else "white", fontsize=10)
    ax.axvline(0, color=".35", ls=":", lw=1)
    ax.set_xlim(-6.3, 10.55)
    ax.set_ylim(0.55, 2.52)
    ax.set_yticks([])
    ax.set_xticks([-6, -4, -2, 0, 2, 4.25, 6.25, 8.25, 10.25])
    ax.set_xlabel("相对于各设备原生代码 2 的时间（秒）", fontproperties=f)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    return place(fig, output, "dlr_windows", ["open_dlr_coupling_v1.yaml"])


def dlr_figure(output, checks):
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_IN, 2.58), layout="constrained",
                             sharey=True)
    f = font()
    references = ["history", "history_capacity", "donor", "wrong_geometry", "early_donor_test"]
    for ax, name, title in zip(axes, ("raw_long", "projected_long"),
                               ("原始长光路", "扣除短光路预测量"), strict=True):
        points = checks["primary", name].loc[references]
        y = np.arange(len(references))
        values = points.mean_nmse_reduction.to_numpy()
        ax.errorbar(values, y, xerr=np.maximum(0, [values - points.low, points.high - values]),
                    fmt="o", c="#006B68", capsize=2.9, markersize=4.8, zorder=4)
        ax.axvline(0, color="#505B60", linewidth=.9)
        ax.axvline(.02, color="#B16038", linestyle="--", linewidth=1)
        ax.set(title=title, yticks=y, yticklabels=[METHODS[x] for x in references])
        ax.title.set_fontproperties(f)
        for tick in ax.get_yticklabels():
            tick.set_fontproperties(f)
        ax.set_xlim(-.026, .023)
        ax.set_xticks([-.02, -.01, 0, .01, .02], ["−.02", "−.01", "0", ".01", ".02"])
        ax.grid(axis="x", alpha=.18, zorder=0)
    axes[0].set_ylim(4.48, -.48)
    return place(fig, output, "dlr_paired_effects",
                 ["dlr_coupling/people.csv", "dlr_coupling/paired_contrasts.csv"])


def optical_figure(output, table):
    f = font()
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 2.27), layout="constrained")
    keys = ["released_hdf5_vs_vendor_txt", "prahl_two_end_wavelength",
            "labnirs_published_reference", "prahl_three_wavelength"]
    positions = np.arange(len(keys))
    for j, chromophore in enumerate(COLORS):
        r = [table.loc[key, chromophore].median_r for key in keys]
        ax.barh(positions + (j * 2 - 1) * .145, r, .25, label=chromophore,
                color=["#006B68", "#BC652C"][j])
    ax.set_yticks(positions, ["发布 HDF5 色团", "两端波长换算", "LABNIRS 参照换算", "三波长换算"],
                  fontproperties=f)
    ax.set_xticks(np.arange(6) / 5)
    ax.set_xlim(-.075, 1.04)
    ax.axvline(0, color=".4", linewidth=1)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=.22, zorder=0)
    ax.set_xlabel("与同条光路厂商色团输出的 Pearson 相关中位数", fontproperties=f)
    return place(fig, output, "mind_optical_audit",
                 ["mind/optical_audit_v5_1/summary.json", "mind/optical_audit_v5_1/aggregate.csv"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BODY = r"""
\sect{开放研究 v5 第一阶段\quad 2026 年 12 月 2 日}{双设备事件预测与光学来源核验}
\p{脑电（EEG）和功能近红外光谱（fNIRS）以不同时间尺度记录头部信号。上一阶段显示，离散词表能够保留部分双色血红蛋白形态。要判断早期 EEG 是否提供试次特异信息，需要控制同一任务块的共同变化，并在光学端直接测量对浅表成分较敏感的短光路。本阶段使用德国航空航天中心（DLR）公开座舱记录检验这种关系，并核查另一套 MIND 运动想象记录的光学来源。}
\labelp{在 DLR 中，真实 EEG 没有改善主要长光路的预测}
\p{9 名参与者共具备 791 个匹配的双设备代码 2 事件。33 个事件未通过 EEG 窗口质控，758 个进入两条预定长光路的共同评分。光学历史模型的归一化均方误差（NMSE）为 @RAW_H@，加入同一事件的早期 EEG 后为 @RAW_E@，九人均未改善。将同人、同任务块、同阶段的完整供体 EEG 用于独立训练得到 @RAW_D@。扣除短光路可预测成分后，早期 EEG 相对光学历史仍未显示预设的跨人收益。}
\labelp{MIND 的替代输入可追溯到厂商三级波长记录}
\p{对同一记录的 66,576 个采样点与对应光路逐一核对后，发布 SNIRF 的色团标签与说明文件的三波长吸光度声明冲突。发布时间轴与厂商表格完全一致，但内容不能数值重放厂商双色输出。可逐时刻重算的三波长相对指数在可比较光路上与厂商输出方向一致，相关中位数接近 1。原始设备标记和辅助通道通过同一记录的读入核验。}
\p{本阶段交付一项带原生短光路对照的留人测量结果和一项独立采集的单记录来源审计。MIND 的全组方向识别和延迟预测属于后续报告。}
\src{DLR 来源为 Hamann 等的\href{https://doi.org/10.3389/fphys.2026.1893570}{原始研究}和\href{https://doi.org/10.17605/OSF.IO/YXRKE}{公开数据}（CC BY 4.0）。MIND 来源为 Feng 等的\href{https://doi.org/10.1038/s41597-026-07807-x}{原始研究}和\href{https://doi.org/10.57760/sciencedb.34326}{ScienceDB V4}（CC BY-NC 4.0）。}
\newpage

\sect{DLR 事件与光路}{时间间隔和物理光路限定预测对象}
\p{原论文设计每次座舱记录计划 104 个航向指令。本研究以两台设备均记录的代码 2 为零点。13 条候选记录中有 4 条因原生采集分段或事件支持不连续而未纳入。九条记录包含 791 个匹配事件。对齐使用原生事件间隔，并以不同代码与任务块边界核查，保留记录中的最大时间偏差为 @CLOCK@ 毫秒。代码 2 有可复算的时间身份，发布材料尚不足以把全部配对事件逐一对应到航向指令。}
\p{光学数据使用 760 和 850 nm。每条记录有 17 条约 25.5～38.5 mm 的长光路和 8 条约 7.3～8.4 mm 的短光路。主要目标为同一光源的 S1–D1 与 S1–D6，实际距离分别为 26.86 与 37.36 mm。共享的 S1–D8 短光路为 7.31 mm。双波长光强取对数并用事件前 −10～−8 秒建立参考，经光路距离和固定差分路径长度因子 6 的近似修正 Beer–Lambert 换算得到相对 HbO 与 HbR。}
\pic{1}{figures/dlr_windows.png}
\figcaption{事件零点来自各设备原生代码 2。EEG 用 F3、Fz 和 F4 的 4～8 Hz 相对功率，按 1 秒划分并减去事件前两个 1 秒窗口的平均。光学历史以 2 秒窗汇总。晚期长光路目标含 4 个连续的 2 秒窗，起点较 EEG 截止晚 0.25 秒。}
\p{按参与者划分三折外层留出。在两个内层参与者折上选择岭惩罚和额外输入权重，各臂共享光学历史、任务块和块内阶段。光学容量对照加入六维历史平方项。另训同一人同一任务块和早晚阶段的异事件供体，要求两个设备的完整 20.25 秒片段互不重叠。最短配对间隔为 @DONOR_GAP@ 秒。}
\src{\texttt{open\_dlr\_coupling\_v1.yaml}、\texttt{dlr\_alignment/public\_summary.json} 及 \texttt{dlr\_coupling/verification.json}。}
\newpage

\sect{DLR 留人实测}{短光路校正后未检出稳定的 EEG 收益}
\p{在训练参与者的 −10～−4 秒拟合双色短光路到长光路的线性投影。校正目标从晚期长光路测量中扣除该投影。晚期短光路仅参与构造评分目标，各模型的光学输入仍截止于事件前。}\p{每位留出参与者使用其外层拟合人员的目标标准差。对每个光路、色团和时窗的残差平方除以同一单元的拟合方差，先平均时窗和色团，再平均事件、光路和参与者。下表仅用两条主要长光路共享的 758 个事件，NMSE 越小越好。}
\tablefit{\begin{tabular}{lrr}
\toprule 模型输入 & 原始长光路 NMSE & 扣除短光路预测量后 NMSE \\ \midrule
@DLR_ROWS@
\bottomrule
\end{tabular}}
\pic{1}{figures/dlr_paired_effects.png}
\figcaption{青点为 9 名参与者的配对差均值，误差棒为 4,000 次按参与者重抽样的 95\% 百分位区间。正值表示真实早期 EEG 的 NMSE 较低。实线为零，虚线为预设的 0.02 实用收益线。主要判据还要求至少 75\% 的参与者改善。}
\p{原始长光路相对光学历史的平均差为 @RAW_DIF@，区间为 @RAW_CI@。加入真实 EEG 的两个主光路共六个外折有五折选择零 EEG 权重，短光路目标和事件前目标各六折均选择零。在留出的事件前样本中，同源短光路解释长光路 HbO 的决定系数为 @R2_O@，HbR 为 @R2_R@。校正之所以对两色约束程度不同，在于该投影对 HbR 的留人预测更弱。}
\p{本实验给出的证据范围限于匹配设备事件、两条指定光路和上述早期 EEG 表示。在 17 条长光路的探索性汇总中，真实 EEG 相对光学历史的收益为 @ALL_DIF@，区间为 @ALL_CI@，且相对独立训练供体的差值为 @ALL_DONOR@。}
\src{\texttt{dlr\_coupling/people.csv}、\texttt{paired\_contrasts.csv}、\texttt{report\_aggregate.json} 与 \texttt{verification.json}。}
\newpage

\sect{MIND 光学复核}{公开标签与厂商吸光度处于不同坐标}
\p{V4 文件说明把光学信号列为 780、805、830 nm 对应的 153 列吸光度。同一记录的 SNIRF 实际为 102 列，标作 51 对 HbO/HbR，且颜色值缺少显式物理单位。首轮读取因此停在特征生成前。厂商表格同时给出三波长有符号吸光度和双色输出，可用固定物理变换核查色团坐标。}
\pic{1}{figures/mind_optical_audit.png}
\figcaption{条长为同一光路的相关系数在可评分光路的中位数。按发布光路编号直接比较时有 47 条光路的两个来源具有非零方差。由厂商吸光度进行的三个固定换算各用 49 条可评分的厂商光路。该图的独立记录数为 1。}
\p{发布 HDF5 对厂商输出的相关中位数分别为 @HDF_O@ 和 @HDF_R@，总时间网格最大差为 0 秒。厂商同色团的相邻差分绝对值至少为 0.00001 时，两文件差分的符号一致率为 @SLOPE@\%。厂商吸光度逐时刻进行三波长转换后，HbO 与 HbR 的相关中位数为 @PRAHL_O@ 和 @PRAHL_R@，拟合斜率中位数为 @S_O@ 和 @S_R@。高相关和正斜率支持重现该记录的主要色团变化，斜率的数值说明固定换算与厂商输出存在比例差异。报告以相对色团指数描述这一结果。}
\p{厂商仪器与发布几何资料的编号有 47/51 条相符。4 条编号冲突的光路和两条双色均恒定的通道均另有记录，空间分析按核验后的有效光路取值。厂商任务标记相对发布事件表的最大差为 @MARKER_SHIFT@ 秒。按每小节首个事件对齐两个原生设备后，全部 40 个方向事件均在预定阈值内，最大残差为 @NATIVE_ALIGN@ 毫秒。这一区别决定了原始预测窗口所使用的事件坐标。}
\src{\texttt{mind/analysis\_pilot\_failure\_public.json}、\texttt{mind/optical\_audit\_v5\_1/summary.json} 与 \texttt{aggregate.csv}。\newline\hspace*{5em}\texttt{mind/vendor\_source\_qualification\_v5\_1/pilot\_public.json}。}
\newpage

\sect{MIND EEG 与协议}{单记录验证支持保留实际辅助测量}
\p{同一训练记录的 Curry 原始文件提供 69 列，包括 64 个头皮 EEG、水平眼电、垂直眼电、心电、肌电和数字触发。标准发布脑电的 64 个头皮通道与其对应原始通道比较，每通道 @NSAMPLES@ 个采样点的最小相关为 @SCALP_R@，最大的直接样本均方根差为 @SCALP_RMSE@ µV，采样率均为 1,000 Hz。}
\tablefit{\begin{tabularx}{\linewidth}{@{}lX@{}}
\toprule 核查对象 & 单记录结果与用途 \\ \midrule
触发 & 解码固定高字节后，40 个方向事件和 2 个会话锚点均可从原始触发轨迹重放。方向事件相对发布 EEG 最大误差为 0 个采样点。 \\
眼电、心电与肌电 & 120 个预定方向事件窗口均完整。所有辅助信号均有限且有变化，用于直接测试测量混杂。 \\
分类日程 & 四个方向分属两个固定的小节，模型在同一小节内比较两个方向。只知道小节的四分类参照为 50\%。 \\
\bottomrule
\end{tabularx}}
\p{后续方案按独立参与者和采集分组。已知提示方向只作为光学预测的共同条件，方向分类器以信号为输入。比较眼电等辅助信号、头皮 EEG、光学单模态和双模态表现，才能将同一人的眼动或肌电替代解释纳入拟合。发布任务的箭头本身标记方向，因此观察到方向识别仍需结合视觉线索和实际运动对照解释。}
\labelp{版本与可复算证据}
\p{DLR 首次运行把单样本数组传给具有最小样本数要求的光学矩阵接口，导致在拟合前退出。修复后以同一科学合同重跑，保存了原失败身份和拟合表。DLR 核验通过 1,575 行参与者评分、180 项配对比较及跨路径累计 14,399 个带时钟支持的供体分配，波形重放最大差为 0。MIND 首次未运行拟合，本报告仅引用后续单记录光学和脑电审计。}
\src{\texttt{mind/aux\_pilot/summary\_public.json}、\texttt{hardware\_trigger\_public.json}。\newline\hspace*{5em}\texttt{open\_mind\_direction\_v5.yaml} 与 \texttt{dlr\_coupling/model\_failure.json}。}
\end{document}
"""


def ci(frame, reference="history"):
    r = frame.loc[reference]
    return f"[{r.low:+.5f}, {r.high:+.5f}]"


def substitutions(sources, stats, optical):
    dlr, check = sources["dlr"], sources["dlr_verify"]
    audit, auxiliary = sources["optical"], sources["curry"]
    aggregate = sources["dlr_aggregate"]
    original = aggregate["primary_means"]["raw_long"]
    projected = aggregate["primary_means"]["projected_long"]
    raw_contrasts = stats["primary", "raw_long"]
    all_long = stats["all_long", "raw_long"]
    r_squared = aggregate["held_projection_r2"]
    native = sources["native"]
    if (native["status"], native["geometry_pairs_verified"], native["optical_pairs"],
            native["directions_within_timing_bound"], native["directions"]) != ("completed", 47, 51, 40, 40):
        raise ValueError("native pilot counts differ")
    table = [[label, f"{original[method]:.5f}", f"{projected[method]:.5f}"]
             for method, label in [("history", "光学历史"), ("history_capacity", "同宽光学历史"),
                                   ("early", "真实早期 EEG"), ("donor", "独立训练供体 EEG"),
                                   ("wrong_geometry", "后部 EEG")]]
    return dict(
        RAW_H=f'{original["history"]:.5f}', RAW_E=f'{original["early"]:.5f}',
        RAW_D=f'{original["donor"]:.5f}', DLR_ROWS=rows(table),
        RAW_DIF=f'{raw_contrasts.loc["history", "mean_nmse_reduction"]:+.5f}', RAW_CI=ci(raw_contrasts),
        ALL_DIF=f'{all_long.loc["history", "mean_nmse_reduction"]:+.5f}', ALL_CI=ci(all_long),
        ALL_DONOR=f'{all_long.loc["donor", "mean_nmse_reduction"]:+.5f}',
        CLOCK=f'{1e3 * dlr["max_observed_cross_clock_mismatch_seconds"]:.2f}',
        DONOR_GAP=f'{check["minimum_donor_gap_both_native_clocks_s"]:.3f}',
        R2_O=f'[{r_squared["HbO"][0]:.3f}, {r_squared["HbO"][1]:.3f}]',
        R2_R=f'[{r_squared["HbR"][0]:+.3f}, {r_squared["HbR"][1]:+.3f}]',
        HDF_O=f'{optical.loc["released_hdf5_vs_vendor_txt", "HbO"].median_r:.4f}',
        HDF_R=f'{optical.loc["released_hdf5_vs_vendor_txt", "HbR"].median_r:+.4f}',
        SLOPE=f'{100 * audit["alignment"]["slope_sign_agreement_on_nonzero_vendor_steps"]:.2f}',
        PRAHL_O=f'{optical.loc["prahl_three_wavelength", "HbO"].median_r:.5f}',
        PRAHL_R=f'{optical.loc["prahl_three_wavelength", "HbR"].median_r:.5f}',
        S_O=f'{optical.loc["prahl_three_wavelength", "HbO"].vendor_slope_median:.3f}',
        S_R=f'{optical.loc["prahl_three_wavelength", "HbR"].vendor_slope_median:.3f}',
        MARKER_SHIFT=f'{native["max_abs_vendor_vs_bids_marker_discrepancy_s"]:.3f}',
        NATIVE_ALIGN=f'{1e3 * native["max_abs_first_referenced_native_alignment_s"]:.0f}',
        NSAMPLES=f'{auxiliary["shared_scalp_samples_per_channel"]:,}',
        SCALP_R=f'{auxiliary["min_scalp_r"]:.12f}',
        SCALP_RMSE=f'{auxiliary["max_scalp_sample_rmse_uv"]:.5f}',
    )


def verify_pdf(output):
    path = output / "report.pdf"
    audit = []
    with fitz.open(path) as doc:
        if len(doc) != 5:
            raise ValueError(f"expected five authored pages, found {len(doc)}")
        for page in doc:
            words = page.get_text("words")
            cjk = sum("\u4e00" <= c <= "\u9fff" for c in page.get_text())
            if not words or cjk < 170:
                raise ValueError(f"searchable Chinese body too small at page {page.number+1}")
            box = fitz.Rect(min(w[0] for w in words), min(w[1] for w in words),
                            max(w[2] for w in words), max(w[3] for w in words))
            if not fitz.Rect(39, 32, 555, 830).contains(box):
                raise ValueError(f"content exceeds the printable area at page {page.number+1}: {box}")
            resolution = []
            for image in page.get_images():
                for rect in page.get_image_rects(image[0]):
                    pitch = round(image[2] * 72 / rect.width)
                    if not (200 <= pitch <= 300 and fitz.Rect(48, 43, 547, 780).contains(rect)):
                        raise ValueError(f"bitmap resolution or position issue at page {page.number+1}")
                    resolution.append(pitch)
            audit.append(dict(page=page.number+1, searchable_cjk=cjk, bitmap_ppi=resolution))
    images = subprocess.check_output(["pdfimages", "-list", str(path)], text=True)
    if sum(len(item["bitmap_ppi"]) for item in audit) != 3 or len(images.splitlines()[2:]) != 3:
        raise ValueError("expected exactly three embedded bitmap charts")
    return dict(status="passed", pages=audit, pdfimages_rows=images.splitlines()[2:], pdf_sha256=digest(path))


def build(output):
    paths = dict(dlr="dlr_coupling/public_summary.json", dlr_verify="dlr_coupling/verification.json",
                 dlr_aggregate="dlr_coupling/report_aggregate.json",
                 dlr_failure="dlr_coupling/model_failure.json",
                 optical="mind/optical_audit_v5_1/summary.json", curry="mind/aux_pilot/summary_public.json",
                 native="mind/vendor_source_qualification_v5_1/pilot_public.json",
                 trigger="mind/aux_pilot/hardware_trigger_public.json",
                 mind_failure="mind/analysis_pilot_failure_public.json")
    sources = {key: evidence(path) for key, path in paths.items()}
    dlr_stats = verify_dlr(sources)
    optical = verify_mind(sources)
    properties = substitutions(sources, dlr_stats, optical)
    tex = PREAMBLE.replace("脑电与近红外的生理表示实测报告", "双设备事件预测与光学来源核验") + BODY
    for key, value in properties.items():
        tex = tex.replace("@" + key + "@", value)
    if re.search(r"@[A-Z_]+@", tex):
        raise ValueError("unresolved report value")
    output.mkdir(parents=True, exist_ok=False)
    (output / "figures").mkdir()
    figure_sources = [time_figure(output), dlr_figure(output, dlr_stats), optical_figure(output, optical)]
    (output / "report.tex").write_text(tex, encoding="utf-8")
    with TemporaryDirectory(prefix="open_v5_report_") as scratch:
        for _ in range(2):
            result = subprocess.run(
                ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "-output-directory", scratch, "report.tex"],
                cwd=output, text=True, capture_output=True, check=False,
            )
            if result.returncode:
                raise RuntimeError(result.stdout[-5000:] + result.stderr[-1800:])
        log = (Path(scratch) / "report.log").read_text(encoding="utf-8")
        faults = [line for line in log.splitlines() if "Overfull" in line or "Missing character" in line]
        if faults:
            raise RuntimeError("\n".join(faults))
        shutil.copyfile(Path(scratch) / "report.pdf", output / "report.pdf")
    (output / "figure_sources.json").write_text(json.dumps(figure_sources, indent=2) + "\n", encoding="utf-8")
    audit = verify_pdf(output)
    audit["inputs_sha256"] = {path: digest(RUN / path) for path in paths.values()}
    audit["generator_sha256"] = digest(Path(__file__))
    (output / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--export-dlr-aggregate", action="store_true")
    args = parser.parse_args()
    if args.export_dlr_aggregate:
        export_dlr_aggregate()
    else:
        build(args.output)
