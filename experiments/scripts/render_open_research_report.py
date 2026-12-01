#!/usr/bin/env python3
"""Render a dated Chinese PDF from the public v4 research evidence, without data access."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v4"
DEFAULT_OUTPUT = RUN / "report_v1"
TASKS = dict(mental_arithmetic="心算", wg="词生成", motor_imagery="运动想象", nback="n-back")
COLORS = ("HbO", "HbR")


def summary(folder):
    data = json.loads((RUN / folder / "summary.json").read_text(encoding="utf-8"))
    if data["status"] != "completed":
        raise ValueError(f"{folder} does not have a completed result")
    return data


def assert_number(expected, observed):
    if not math.isclose(expected, observed, rel_tol=2e-6, abs_tol=2e-7):
        raise ValueError(f"retained summary and participant table disagree: {expected} vs {observed}")


def rows(items):
    return "\n".join(" & ".join(str(item) for item in row) + r" \\" for row in items)


def average(frame, metric):
    return float(frame.groupby("subject")[metric].mean().mean())


def contrast_rows(budget, panel):
    table = []
    for task, label in TASKS.items():
        person, events = len(budget["support"][task]["people"]), budget["support"][task]["events"]
        values = []
        for color in COLORS:
            peers = panel.loc[panel.task.eq(task) & panel.color.eq(color)]
            contrast = next(item for item in budget["contrasts"] if
                            (item["task"], item["color"], item["metric"], item["reference"], item["candidate"])
                            == (task, color, "wave_nmse", "local", "ordered_budget"))
            for mode, reference in [("local", "reference_mean"), ("ordered_budget", "candidate_mean")]:
                assert_number(contrast[reference], average(peers.loc[peers["mode"].eq(mode)], "wave_nmse"))
            values.append(f"{contrast['reference_mean']:.4f} $\\rightarrow$ {contrast['candidate_mean']:.4f}")
        table.append([label, person, events, *values])
    return rows(table)


def utility_rows(utility):
    people = pd.read_csv(RUN / "codec_utility/people.csv")
    table = []
    methods = [("raw_eeg", "eeg"), ("local_decoded", "full"), ("whole_residual_decoded", "full"),
               ("raw_hb", "full"), ("raw_wave", "full")]
    for task in ("mental_arithmetic", "wg"):
        scores = []
        for method, view in methods:
            score = next(item["ba"] for item in utility["scores"] if
                         (item["task"], item["arm"], item["view"]) == (task, method, view))
            assert_number(score, average(people.loc[people.task.eq(task) & people.arm.eq(method)
                                                   & people.view.eq(view)], "ba"))
            scores.append(f"{score * 100:.2f}\\%")
        table.append([TASKS[task], *scores])
    return rows(table)


def lag_rows(folder, references):
    record = summary(folder)
    table, point = [], {}
    for task, task_data in record["tasks"].items():
        people = pd.read_csv(RUN / folder / task / "person_scores.csv")
        people = people.loc[people.site.eq("all") & people.color.eq("both")]
        effects = {item["reference"]: item for item in task_data["effects"]}
        paired = effects[references[0]]["paired_nmse"]
        assert_number(paired, average(people.loc[people.method.eq("paired")], "nmse"))
        line = [TASKS[task], f"{paired:.5f}"]
        for reference in references:
            effect = effects[reference]
            if reference in set(people.method):
                assert_number(effect["reference_nmse"], average(people.loc[people.method.eq(reference)], "nmse"))
            line.append(f"{effect['reference_nmse']:.5f}")
        table.append(line)
        point[task] = effects
    return rows(table), point


def calibration_rows():
    record = summary("dispersion_calibration")
    people = pd.read_csv(RUN / "dispersion_calibration/people.csv")
    table = []
    for method, label in [("constant_aligned", "恒定尺度"), ("hb_aligned", "Hb 历史"),
                          ("paired_aligned", "Hb + 真实 EEG"), ("donor_donor", "Hb + 供体 EEG")]:
        value = record["scores"][method]
        subset = people.loc[people.arm.eq(method)]
        for field in ("nll", "coverage90", "width90", "wis"):
            assert_number(value[field], average(subset, field))
        table.append([label, f"{value['nll']:.4f}", f"{100*value['coverage90']:.1f}\\%",
                      f"{value['width90']:.3f}", f"{value['wis']:.4f}"])
    return rows(table)


def shape_rows():
    shape = summary("hb_shape_v2")
    factor = summary("hb_factorized")
    panel = pd.read_csv(RUN / "hb_factorized/people.csv")
    table = []
    for task in ("mental_arithmetic", "wg"):
        for color in COLORS:
            vals = {}
            for mode in ("whole_residual", "shape_residual", "factorized_fit_grid"):
                item = next(item for item in factor["equal_person_means"] if
                            (item["task"], item["color"], item["mode"]) == (task, color, mode))
                subset = panel.loc[panel.task.eq(task) & panel.color.eq(color) & panel["mode"].eq(mode)]
                for key in ("centered_nmse", "wave_nmse"):
                    assert_number(item[key], average(subset, key))
                vals[mode] = item
            pair = next(item for item in shape["contrasts"] if
                        (item["task"], item["color"], item["metric"], item["reference"], item["candidate"])
                        == (task, color, "centered_nmse", "whole_residual/full", "shape_residual/full"))
            assert_number(pair["candidate_mean"], vals["shape_residual"]["centered_nmse"])
            table.append([TASKS[task], color, *[f"{vals[mode]['centered_nmse']:.4f}" for mode in vals],
                          f"{vals['factorized_fit_grid']['wave_nmse']:.4f}"])
    return rows(table)


def external_content(draft):
    visual = summary("visual_codec")
    visual_people = pd.read_csv(RUN / "visual_codec/people.csv")
    visual_values = []
    for color in COLORS:
        item = next(row for row in visual["primary"] if
                    (row["source"], row["color"], row["metric"], row["arm"])
                    == ("mental_arithmetic", color, "wave_nmse", "whole_residual"))
        peers = visual_people.loc[visual_people.source.eq("mental_arithmetic") & visual_people.color.eq(color)]
        for arm, name in [("local", "local"), ("whole_residual", "candidate")]:
            assert_number(item[name], average(peers.loc[peers.arm.eq(arm)], "wave_nmse"))
        visual_values.append(rf"{item['local']:.4f} $\rightarrow$ {item['candidate']:.4f}")
    support = visual["clips"]["validation"]
    visual_text = rf"\p{{Visual 独立设备的公开开发数据含 {support['people']} 人与 {support['registered_pictures']} 张图片。以看图后六秒为观察范围，在训练人中按共同正增益校准。冻结心算词从两秒局部换到六秒全段后，HbO、HbR 完整波形 NMSE 分别为 {visual_values[0]} 和 {visual_values[1]}，两种色团均有 3 人改善。}}"
    primary_folder = "cmx_transfer/codec"
    primary_path = RUN / primary_folder / "summary.json"
    if not primary_path.is_file() and draft:
        return dict(CMX=r"\p{独立采集页在实测评分核验后补齐。}", CMX_FIG="", CMX_BUDGET="",
                    VISUAL=visual_text, CMX_LEAD="独立心算队列结果待核验。")
    result = summary(primary_folder)
    item, support = result["primary"], result["assessed"]
    peers = pd.read_csv(RUN / primary_folder / "people.csv").query("mapping == 'calibrated'")
    for arm, key in [("local", "local_mean"), ("whole_residual", "candidate_mean")]:
        assert_number(item[key], average(peers.loc[peers["mode"].eq(arm)], "centered_nmse"))
    assert item["people"] == support["scored_people"]
    paired = peers.groupby(["subject", "mode"]).centered_nmse.mean().unstack()
    improvement = paired["local"] - paired["whole_residual"]
    assert_number(item["mean_improvement"], float(improvement.mean()))
    assert item["people_improved"] == (improvement > 0).sum()
    contrasts = pd.read_csv(RUN / primary_folder / "contrasts.csv").query("candidate == 'whole_residual'")
    wave = contrasts.query("mapping == 'calibrated' and color == 'mean_HbO_HbR' and metric == 'wave_nmse'").iloc[0]
    identity = contrasts.query("mapping == 'relative_recipe_identity' and color == 'mean_HbO_HbR' and metric == 'centered_nmse'").iloc[0]
    centered = contrasts.query("mapping == 'calibrated' and metric == 'centered_nmse'").set_index("color")
    secondary = pd.read_csv(RUN / primary_folder / "contrasts.csv").query(
        "mapping == 'calibrated' and color == 'mean_HbO_HbR' and metric == 'centered_nmse'"
    ).set_index("candidate")
    secondary_shape = secondary.loc["shape_residual"]
    secondary_factor = secondary.loc["factorized_fit_grid"]
    for arm, point in [("shape_residual", secondary_shape), ("factorized_fit_grid", secondary_factor)]:
        vals = peers.loc[peers["mode"].eq(arm)]
        assert_number(point.candidate_mean, average(vals, "centered_nmse"))
    line = (f"校准后，双色中心化误差差值为 {item['mean_improvement']:+.4f}"
            f"（两秒减六秒，95% 被试配对区间 [{item['low']:.4f}, {item['high']:.4f}]）。")
    direction = ("该结果支持这项离线形态优势的跨采集复验。" if result["supports_replication_direction"]
                 else "主终点未达到预定的同方向标准。")
    lead = (f"独立心算采集在 {support['scored_people']} 名评估被试上复核同一个冻结词表。{line}{direction}"
            f"校准后的完整波形误差由 {wave.local_mean:.4f} 降至 {wave.candidate_mean:.4f}，"
            f"{wave.people_improved} 人改善。")
    line_tex = line.replace("%", r"\%")
    external = rf"""\p{{最终可评分 {support['scored_people']}／{support['planned_people']} 人、{support['scored_clips']:,}／{support['planned_clips']:,} 个片段。主终点按源训练方差归一化，在色团和三次初始化内平均后，被试等权。中心化 NMSE 从 {item['local_mean']:.4f} 变为 {item['candidate_mean']:.4f}，{item['people_improved']} 人改善。{line_tex}{direction}}}
\p{{校准后，完整波形 NMSE 从 {wave.local_mean:.4f} 降至 {wave.candidate_mean:.4f}，{wave.people_improved} 人改善。中心化误差的 HbO 变化 {centered.loc['HbO', 'mean_improvement']:+.4f}，HbR 为 {centered.loc['HbR', 'mean_improvement']:+.4f}。不拟合外部仿射的数值恒等敏感性分析，双色中心化误差从 {identity.local_mean:.4f} 降至 {identity.candidate_mean:.4f}，{identity.people_improved} 人改善。外部尺度选择改变了对普通六秒词的判断。}}
\p{{预定次要比较中，形态加权及形态分解的中心化误差分别为 {secondary_shape.candidate_mean:.4f} 和 {secondary_factor.candidate_mean:.4f}，相对两秒模型分别有 {secondary_shape.people_improved} 和 {secondary_factor.people_improved} 人改善。形态分解的平均改善为 {secondary_factor.mean_improvement:.4f}，配对区间 [{secondary_factor.low:.4f}, {secondary_factor.high:.4f}]。其水平误差增加。}}"""
    budget_text = ""
    if (RUN / "cmx_transfer/budget/summary.json").is_file():
        matched = summary("cmx_transfer/budget")
        table = pd.read_csv(RUN / "cmx_transfer/budget/participant_pairs.csv")
        for entry in matched["endpoints"]:
            subset = table.loc[table.comparison.eq(entry["comparison"])]
            assert_number(entry["reference_mean"], average(subset, "reference_score"))
            assert_number(entry["candidate_mean"], average(subset, "candidate_score"))
        permuted = next(entry for entry in matched["endpoints"] if entry["comparison"] == "branch_primary")
        local = next(entry for entry in matched["endpoints"] if entry["comparison"] == "branch_secondary")
        budget_text = rf"\p{{事先登记的同参数次要比较每臂共有 640 个字典系数。有序时间基函数的中心化 NMSE 为 {permuted['candidate_mean']:.4f}，置乱为 {permuted['reference_mean']:.4f}，配对收益 {permuted['mean_delta']:+.4f}。相对同容量两秒局部码 {local['reference_mean']:.4f}，中心化误差的平均收益为 {local['mean_delta']:+.4f}。}}"
    caption = (r"\figcaption{每根柱为一名独立被试的两秒局部减六秒全段中心化误差。"
               r"高于零表示六秒模型误差更低。尺度校准与字典的更新机会按合同固定。}")
    return dict(CMX=external, CMX_FIG=caption, CMX_BUDGET=budget_text, VISUAL=visual_text,
                CMX_LEAD=lead.replace("%", r"\%"), CMX_PNG=primary_folder + "/people_effects.png")


PREAMBLE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=18mm,top=17mm,bottom=18mm]{geometry}
\usepackage{fontspec,xeCJK,xcolor,graphicx,booktabs,tabularx,array,hyperref}
\setmainfont{Liberation Sans}
\setCJKmainfont[BoldFont={Noto Sans CJK SC Bold}]{Noto Sans CJK SC}
\hypersetup{pdfencoding=auto,colorlinks=true,linkcolor=blue,urlcolor=blue,pdftitle={脑电与近红外的生理表示实测报告}}
\definecolor{ink}{HTML}{17262D}
\definecolor{teal}{HTML}{006B68}
\definecolor{muted}{HTML}{405963}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{8pt}
\renewcommand{\arraystretch}{1.25}
\linespread{1.13}
\setlength{\emergencystretch}{2em}
\newcommand{\sect}[2]{\vspace*{1mm}{\color{teal}\small\bfseries #1}\par\vspace{2mm}{\color{ink}\LARGE\bfseries #2}\par\vspace{3mm}}
\newcommand{\labelp}[1]{\par\vspace{1mm}{\large\bfseries\color{teal}#1}\par}
\newcommand{\p}[1]{#1\par}
\newcommand{\pic}[2]{\par\begin{center}\includegraphics[width=#1\linewidth]{#2}\end{center}\vspace{-2mm}}
\newcommand{\figcaption}[1]{\par{\footnotesize\color{muted}#1}\par}
\newcommand{\src}[1]{\par\vfill\noindent\textcolor{teal}{\footnotesize 保留证据}\quad{\footnotesize\color{muted}#1}\par}
\newcommand{\tablefit}[1]{\par\begin{center}\small #1\end{center}\par}
\pagestyle{plain}
\begin{document}
\color{ink}
"""

BODY = r"""
\vspace*{15mm}
{\color{teal}\large 2026 年 12 月 1 日\quad 开放研究阶段实测报告}\par\vspace{7mm}
{\Huge\bfseries 脑电与近红外的生理表示\par\vspace{2mm}时序结构、测量保留与任务效用}\par\vspace{8mm}
\p{功能近红外光谱（fNIRS）的含氧血红蛋白（HbO）和脱氧血红蛋白（HbR）记录反映不同时间尺度的血氧变化。脑电（EEG）提供时间分辨率更高的电活动。离散表示的设计面临三个可以独立检验的要求，包括保留两条光学曲线的形态和水平，组织随时间重复出现的结构，以及在已知使用条件下改善双模态任务。}
\labelp{主要结果}
\p{保留六秒顺序能改善双色测量重建。同为 12 bit／六秒和 640 个字典系数时，有序六秒模型在四项公开任务的 102 个“被试、初始化、色团”配对中，有 101 个完整波形误差低于两秒局部模型。与同容量时间置乱比较，102 个配对的中心化误差均下降。}
\p{完整波形、形态与任务需要各自的证据。增加形态损失可改善词生成的去均值误差和斜率，整段波形误差同时上升。将同一批六秒词和 EEG 用于任务分类时，心算和词生成的准确率均低于同码率两秒基线。}
\p{模型能把 EEG 加入光学预测，但时滞、错配供体和强同模态基线决定了如何解释这一贡献。本轮两种时序训练与 n-back 预测区间复核均未检出可复现的逐试次 EEG 收益。}
\p{@CMX_LEAD@}
\src{开放研究协议\quad\texttt{open\_research\_v4.yaml}。原固定四路整数及教师监督模型保留各自的历史证据身份。}
\newpage

\sect{表示与正交对照}{有序六秒编码的波形优势在等容量下保留}
\p{输入是单测点、10 Hz 的双色轨迹。所有比较在相同六秒覆盖内输出 12 bit，约为每测点每秒 2 bit。两秒方法顺序发出三个四位整数。有序六秒方法发出一个六位全段整数和三个两位残差整数。解码先查全段形态，再在三个相邻两秒区间各加一次残差。}
\p{局部字典拟合 640 个系数。受限六秒法用 64 个粗词和 4 个共享残差词，每种色团分别将粗词限制在前四个时间余弦基函数、残差词限制在十六个，两级合计 $64\times 4\times 2 + 4\times 16\times 2=640$。时间置乱对照重排同一基函数的样本顺序，保留秩、常数项、训练步骤和输出码率。无秩约束的六秒模型为 7,840 个字典系数。上述方法共用四个训练集位置与尺度参数。}
\tablefit{\begin{tabular}{lrrll}
\toprule 公开开发任务 & 被试 & 事件 & HbO & HbR \\ \midrule
@BUDGET_ROWS@
\bottomrule
\end{tabular}}
\figcaption{表中为两秒局部模型至有序六秒模型的完整波形归一化均方误差（NMSE）。先以训练集测量方差作分母，再按被试等权汇总，数值越低越好。三个初始化在被试内平均。跨任务时被试有重叠。102 个配对是被试、初始化与色团的组合，统计独立单位是被试。}
@BUDGET_FIG@
\figcaption{心算固定、随机和困难示例。黑色为实测曲线，彩色曲线为不同硬码解码结果。相同容量的时间置乱曲线可以出现高频抖动，说明仅增加完整六秒码字支持不足以解释全部优势。}
\src{\texttt{codec\_budget/summary.json}，\texttt{people.csv} 与心算实测波形。}
\newpage

\sect{波形与状态}{分解幅度和形态可以改善去均值曲线}
\p{六秒全段学习优先降低完整波形误差。形态加权将去均值误差在粗词训练目标中的权重增加到基线的四倍，仍使用原两秒残差。分解方案以四位记录双色均值、每种色团两位记录振幅，再用四位记录单位均方根的联合形态。三种方案均以实际发出的硬整数解码。}
\tablefit{\begin{tabular}{llrrrr}
\toprule 任务 & 色团 & 全段 & 形态加权 & 形态分解 & 分解完整误差 \\ \midrule
@SHAPE_ROWS@
\bottomrule
\end{tabular}}
\figcaption{前三列数字为六秒内分别去除实测与重建均值后的 NMSE，以训练测量方差归一化。最后一列保留水平误差。}
@SHAPE_FIG@
\figcaption{每条线依次给出同一开发被试的两秒局部、仿射六秒、普通六秒和形态加权六秒结果。各面板采用各自纵轴。词生成 HbR 的 VP002 与其他被试相差较大。}
\p{VP002 的词生成 HbR 有 514／1,120 个片段超过训练中心化幅度的 99.5 百分位。仅拓宽最高振幅档把这些片段的中心化误差由 16.87 降至 11.74，但有超范围片段的词生成人群逐人均值由 3.81 升至 4.45。合适的振幅分布与可保留的轨迹类别都影响可重建程度。}
\src{\texttt{hb\_shape\_v2/summary.json} 与逐人图，\texttt{hb\_factorized/summary.json}、\texttt{support\_contrasts.csv}。}
\newpage

\sect{迁移与校准}{独立心算采集检验冻结词表}
\p{旧任务记录复验保留两组六秒词的原代码、尺度和初始化。心算至运动想象使用同一设备的四个测点和 185 个事件，词生成至 n-back 使用两项任务共有的两个前额测点和 91 个事件。两组各 4 名开发被试，均未参与源词训练。冻结普通六秒词在两组的全部 48 个配对上改善完整波形误差。}
\p{独立采集使用法国 CMx7-MM 发布版本 1.0.0 的第一次心算会话。每人连续完成一段含 72 个提示的心算。按第一个提示固定八个前额光学测点、每点 29 个互不重叠的六秒窗口。前六名参与者专用于每种色团的正比例仿射校准，评分人群来自其余拟定的 20 名参与者。光学波形先按共同参考换算为相对 Hb，再在连续有效段内作 0.01--0.2 Hz 离线滤波并对齐到 10 Hz。前额分组采用发布设备的模板对应。}
@CMX@
@CMX_FIG@
@CMX_BUDGET@
@VISUAL@
\src{\texttt{codec\_transfer/summary.json}。外部数据及限定子集见 \href{https://nemar.org/dataset/on007554}{CMx7-MM 发布页}与 \texttt{cmx\_transfer/} 的冻结合同和结果。}
\newpage

\sect{词族与时间组织}{重复形态与高阶时序是不同的检验}
\p{词族是在两个色团的实测片段上拟合的离散波形原型。我们用原型的双色波形相似度跨初始化匹配词号，再比较同一片段是否落入对应的词族。普通六秒词在运动想象的跨种子吻合率为 50.5\%，分层机会率为 12.3\%。n-back 分别为 41.6\% 和 10.1\%。这些重合反映模型保留的可复现测量形态。词号没有个体皮层区域和潜在生理来源的归属。}
@SEQUENCE@
@SEQUENCE_FIG@
\figcaption{词生成逐人结果。横轴列出开发被试。左图以含驻留模型为参照，正值表示词号对数损失减少。右图以连续历史岭回归为参照，正值表示下一片段的归一化形态误差减少。}
\p{应用含义取决于模型的可见信息。形态编码看到完整的六秒测量，因此验证的是离线组织与信息保留。中心化词族的波形可能继承连续 Hb 的平滑性、任务相位和当前状态持续性。只有在保留这些因素的对照上出现增益，才能把较高阶的可预测性归于序列结构。}
\src{跨任务词族及分解词在 \texttt{codec\_transfer/}、\texttt{hb\_factorized/}。 @SEQUENCE_SRC@}
\newpage

\sect{下游效用}{硬码重建的提高没有转成分类提高}
\p{任务评价使用同一组六秒词、相同事件及固定的原始 EEG 有序描述。岭回归正则由训练被试内分折选择，开发标签只用于评分。表中平衡准确率为各类召回率的均值，再按被试等权。心算和词生成分别为 4 人、192 事件和 5 人、238 事件。}
\tablefit{\begin{tabular}{lrrrrr}
\toprule 任务 & 仅 EEG & 加两秒 Hb & 加六秒 Hb & 加原始 Hb 属性 & 加原始 Hb 波形 \\ \midrule
@UTILITY_ROWS@
\bottomrule
\end{tabular}}
@UTILITY_FIG@
\figcaption{每个点为一个被试的一种色团的成对结果。纵轴的任务准确率差在同一被试的两个色团点中相同。正向波形增益表示六秒码的误差更低，正向任务增益表示六秒码的准确率更高。两个方向在一些被试上并不一致。}
\p{在词生成中，六秒码加 EEG 比单用 EEG 高 4.43 个百分点，5 人中 4 人改善。心算低 2.01 个百分点。词生成中的这一增益可作为任务特异的双模态效用。它与模型是否逐试次利用真实跨模态关系需分别复核。}
\p{@JOINT@ 从头训练的任务网络在原始有序岭回归之前失去优势。在心算只剩 Hb 时，等权与动态门控均为 67.50\%，专用岭回归为 64.69\%。这一收益在词生成未复现。}
\src{\texttt{codec\_utility/summary.json}、\texttt{joint\_codec/summary.json}、\texttt{task\_gating/summary.json} 及逐人对照。}
\newpage

\sect{时间关系与反事实}{真实 EEG 在两种补全训练中接近匹配供体}
\p{第一种训练在 30 秒公开离线测量内遮住 12 秒 Hb，由可见 Hb 与四点 EEG 恢复双颜色。模型学习 0、1、2、4、6、8 秒的 EEG 视图，比较 Hb-only、打乱时滞与同人同记录同条件的完整错配供体。}
\tablefit{\begin{tabular}{lrrrr}
\toprule 任务 & 真实配对 & 仅 Hb & 时滞打乱 & 推理换供体 \\ \midrule
@LAG_ROWS@
\bottomrule
\end{tabular}}
\p{心算 4 人／190 事件，词生成 5 人／238 事件。词生成相对仅 Hb 的 NMSE 降低 0.03596（逐人配对区间 [-0.00088, 0.10031]），去掉 VP002 后剩 0.00337。保持拟合参数而以完整供体替换 EEG，误差只变化 0.000016。不同来源的读出接近，使目前的误差收益难以归于真实逐试次关系。}
\p{第二种训练直接预测同一人、记录和条件下两个分离试次的四秒光学差。Hb 只用缺口前历史，EEG 截止早于相应 Hb 秒。开发集中，心算为 4 人／58 个试次对，词生成为 5 人／86 个试次对。心算的拟合上限仍限制神经模型，强 Hb 岭回归在两个任务均取得更小的误差。}
\tablefit{\begin{tabular}{lrrrr}
\toprule 任务 & 真实配对 & 同容量仅 Hb & 换供体 & 强 Hb 岭回归 \\ \midrule
@LAG_CONTRAST_ROWS@
\bottomrule
\end{tabular}}
@LAG_FIG@
\figcaption{词生成逐人效应。每名被试是一个独立单位。差值为同一批试次对上参考减真实配对的 NMSE，零线表示平均误差相同。}
\src{\texttt{lag/summary.json}、\texttt{lag\_contrast\_v2\_1/summary.json} 和逐人回放。}
\newpage

\sect{测量可靠性}{预测区间的改善集中在一名被试}
\p{n-back 采用原生双设备时钟。模型视野最晚到第 4 秒，预测随后由第 2、4、6 秒开始的三个两秒窗口。所有方差模型使用相同的 Hb 历史加任务条件均值。15 名训练被试的嵌套留人残差用于拟合误差分布，4 名开发被试、91 个事件用于评分。}
\tablefit{\begin{tabular}{lrrrr}
\toprule 方差输入 & 负对数似然 & 90\% 覆盖 & 宽度（µM） & 区间评分（µM） \\ \midrule
@CALIBRATION_ROWS@
\bottomrule
\end{tabular}}
\p{所有行使用自由度为 6 的 Student-t 分布。先按位点、时段和色团计算边际分数，再对事件和被试取均值。负对数似然和加权区间评分越低越好。覆盖接近 90\% 表示区间校准程度，宽度说明达到该覆盖需要多宽的范围。}
@CALIBRATION_FIG@
\figcaption{左图按训练集尺度四分位画出标准化绝对误差，中图显示同组 90\% 区间的上下尾失配率。右图横轴为逐人预测尺度与绝对误差的秩相关，纵轴为似然收益。}
\p{加入光学历史的似然收益为 0.03153 nats，只有 VP002 获益。去掉该被试后平均似然变差 0.01026 nats。加权区间评分总体变差 0.00326 µM。真实 EEG 相对匹配供体只改善 0.00118 nats，4 人中 2 人改善。独立设备截止条件下，本轮保留个体校准信号，事件级的双模态收益仍缺少跨人复现。}
\src{\texttt{dispersion/summary.json}、 \texttt{dispersion\_tail/summary.json} 与 \texttt{dispersion\_calibration/people.csv}。}
\newpage

\sect{证据索引}{可复算入口与解释范围}
\p{报告汇总的是同批模型在不同问题上的结果。硬码用于完整波形与形态评估，任务读出保留公平的原始输入参照，跨模态增益使用同人同条件供体对照。独立采集分析固定词表并单独拟合校准。报告范围截至首次独立光学词表评估。跨任务 EEG 读出与后续外部实用性实验有独立合同。}
\tablefit{\begin{tabularx}{\linewidth}{@{}lX@{}}
\toprule 核对对象 & 对应保留路径（相对于本阶段运行目录） \\ \midrule
字典系数、码率、波形 & \texttt{codec\_budget/summary.json}，\texttt{people.csv}，\texttt{contrasts.csv} \\
形态误差、分解与尾部 & \texttt{hb\_shape\_v2/summary.json}，\texttt{hb\_factorized/support\_contrasts.csv} \\
跨任务词族与迁移 & \texttt{codec\_transfer/summary.json}，\texttt{people.csv}，样例与词族图 \\
独立采集 & \texttt{cmx\_transfer/input/summary.json} 及同目录下各评价合同和保留结果 \\
同词任务与标签训练 & \texttt{codec\_utility/people.csv}，\texttt{joint\_codec/contrasts.csv} \\
两种时间训练 & \texttt{lag/verification.json}，\texttt{lag\_contrast\_v2\_1/verification.json} \\
区间与人群敏感性 & \texttt{dispersion\_calibration/people.csv}，\texttt{calibration\_bins.csv} \\
\bottomrule
\end{tabularx}}
\labelp{接下来检验的科学问题}
\p{完整的双模态主张要求在同一模型上观察到可复现的状态结构、时序和缺失条件下的互补收益，并优于各使用条件下的强参照。本轮可延伸的对象是六秒双色测量编码。任务识别、逐试次神经血氧耦合与高阶序列的证据仍分别受其反证结果约束。}
\src{项目当前状态及下一步由 \texttt{research\_state/registry.json} 维护。此处为 2026 年 12 月 1 日的实测证据快照。}
\end{document}
"""


def sequence_content(draft):
    folder = "shape_sequence"
    if draft and not (RUN / folder / "summary.json").exists():
        return "留出被试的序列反证完成后补齐。", ""
    sequence = summary(folder)
    people = pd.read_csv(RUN / folder / "people.csv")
    contrasts = {(d["task"], d["baseline"], d["intervention"]): d for d in sequence["contrast"]
                 if d["metric"] == "log2_loss"}
    vals = []
    for task in ("mental_arithmetic", "wg"):
        vals.append([contrasts[task, base, arm]["mean"] for base, arm in
                     [("phase", "first"), ("dwell", "second")]])
        for base, arm in [("phase", "first"), ("dwell", "second")]:
            expected = contrasts[task, base, arm]["mean"]
            a = people.loc[people.task.eq(task)]
            actual = average(a.loc[a.arm.eq(base)], "log2_loss") - average(a.loc[a.arm.eq(arm)], "log2_loss")
            assert_number(expected, actual)
    nulls = {r["task"]: r for r in sequence["exact_null"]}
    content = rf"""\p{{每个测点的 30 秒事件包含五个不重叠六秒片段。训练中拟合按相位、条件和测点分组的词频与转移概率。从第三个片段开始预测词号，三次预测先在事件和测点内汇总，再按被试等权。负对数概率以 bit／次预测表示。相对只用相位，一阶模型在心算和词生成降低 {vals[0][0]:.5f} 和 {vals[1][0]:.5f} bit。加入更早一个词，相对包含当前词与驻留长度的模型分别改变 {vals[0][1]:+.5f} 和 {vals[1][1]:+.5f} bit，负值为误差增加。}}
\p{{将同人、同记录、同条件、同测点、相同相位与当前词以及驻留长度的尾段交换，精确保留一阶转移计数和驻留分布。共有 {nulls['mental_arithmetic']['movable_seed_transitions']:,}／{nulls['mental_arithmetic']['offered_seed_transitions']:,}（心算）和 {nulls['wg']['movable_seed_transitions']:,}／{nulls['wg']['offered_seed_transitions']:,}（词生成）个带初始化的可交换机会。真实序列超过置换的平均幅度分别为 {nulls['mental_arithmetic']['descriptive_real_minus_null_bits']:+.5f} 和 {nulls['wg']['descriptive_real_minus_null_bits']:+.5f} bit，接近零。保留可见上一段连续形态的参照表现更强，较早词号未显示稳定的额外贡献。}}"""
    return content, r"序列逐人结果和置换见 \texttt{shape\_sequence/}。"


def pictures(output):
    figures = {}
    def add(label, source, fraction=1.0):
        path = RUN / source
        target = output / "figures" / (label.lower() + ".png")
        target.parent.mkdir(exist_ok=True)
        max_width = round(240 * (174 * fraction) / 25.4)
        with Image.open(path) as im:
            if im.width / (174 * fraction / 25.4) < 190:
                raise ValueError(f"{source} has inadequate resolution at intended width")
            if im.width > max_width:
                im = im.resize((max_width, round(im.height * max_width / im.width)), Image.Resampling.LANCZOS)
            im.convert("RGB").save(target, dpi=(240, 240), optimize=True)
        figures[label] = str(source)
        return rf"\pic{{{fraction}}}{{{target.relative_to(output).as_posix()}}}"
    return figures, add


def report(output, draft):
    if output.exists():
        raise FileExistsError(f"choose a fresh versioned export path: {output}")
    budget = summary("codec_budget")
    budget_people = pd.read_csv(RUN / "codec_budget/people.csv")
    utility = summary("codec_utility")
    budget_rows = contrast_rows(budget, budget_people)
    capacity_checks = budget_people.pivot(index=["task", "subject", "seed", "color"], columns="mode",
                                        values=["wave_nmse", "centered_nmse"])
    whole_wins = (capacity_checks["wave_nmse"]["ordered_budget"] < capacity_checks["wave_nmse"]["local"]).sum()
    ordered_wins = (capacity_checks["centered_nmse"]["ordered_budget"] < capacity_checks["centered_nmse"]["permuted_budget"]).sum()
    if (len(capacity_checks), whole_wins, ordered_wins) != (102, 101, 102):
        raise ValueError("the retained capacity ablation has different match counts")
    lag, lag_detail = lag_rows("lag", ("hb_only", "scrambled", "paired_donor"))
    assert round(lag_detail["wg"]["hb_only"]["delta_nmse"], 5) == 0.03596
    trial, _ = lag_rows("lag_contrast_v2_1", ("hb_only", "paired_donor", "history_ridge"))
    seq, sequence_src = sequence_content(draft)
    shape = shape_rows()
    utility_table = utility_rows(utility)
    cal = calibration_rows()
    joint = summary("joint_codec")
    residual = summary("joint_residual")
    if len(residual["selected_routes"]) != 4 or any(r["final"]["gain"] != 0 for r in residual["selected_routes"]):
        raise ValueError("the retained anchored residual decisions differ")
    number = len(joint["optimization"])
    kept = sum(item["selected_weight"] == 0 for item in joint["optimization"])
    joint_line = (f"加入任务监督并重新更新硬码中心和读出后，{number} 个任务、结构与初始化组合中，"
                  f"{kept} 个在训练被试折选择零分类损失权重。"
                  "强同模态岭回归上再加跨模态残差时，四个方向的训练留出结果均保留零修正。")
    external = external_content(draft)
    output.mkdir(parents=True)
    figures, add = pictures(output)
    external_fig = external.pop("CMX_PNG", "")
    if external_fig:
        external["CMX_FIG"] = add("CMX_FIG", external_fig, .94) + "\n" + external["CMX_FIG"]
    values = dict(BUDGET_ROWS=budget_rows, SHAPE_ROWS=shape, UTILITY_ROWS=utility_table,
                  LAG_ROWS=lag, LAG_CONTRAST_ROWS=trial, CALIBRATION_ROWS=cal,
                  SEQUENCE=seq, SEQUENCE_SRC=sequence_src, JOINT=joint_line, **external)
    for label, source, fraction in [
        ("BUDGET_FIG", "codec_budget/mental_arithmetic_waveforms.png", .82),
        ("SHAPE_FIG", "hb_shape_v2/centered_by_person.png", .96),
        ("UTILITY_FIG", "codec_utility/waveform_task_tradeoff.png", .98),
        ("LAG_FIG", "lag_contrast_v2_1/wg/paired_effects.png", .79),
        ("SEQUENCE_FIG", "shape_sequence/wg_people.png", .97),
        ("CALIBRATION_FIG", "dispersion_calibration/calibration.png", 1.0),
    ]:
        values[label] = add(label, source, fraction)
    tex = PREAMBLE + re.sub(r"@([A-Z_]+)@", lambda token: values[token.group(1)], BODY)
    source = output / "report.tex"
    source.write_text(tex, encoding="utf-8")
    (output / "figure_sources.json").write_text(json.dumps(figures, indent=2) + "\n", encoding="utf-8")
    with TemporaryDirectory(prefix="open_research_pdf_") as work:
        for _ in range(2):
            fit = subprocess.run(["xelatex", "-halt-on-error", "-interaction=nonstopmode",
                                  "-output-directory", work, source.name],
                                 cwd=output, text=True, capture_output=True, check=False)
            if fit.returncode:
                raise RuntimeError(fit.stdout[-6000:] + fit.stderr[-2000:])
        log = Path(work, "report.log").read_text(encoding="utf-8")
        warnings = [line for line in log.splitlines() if "Overfull" in line or "Missing character" in line]
        if warnings:
            raise RuntimeError("\n".join(warnings))
        shutil.copyfile(Path(work, "report.pdf"), output / "report.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--draft", action="store_true", help="allow a provisional export before CMx evidence")
    args = parser.parse_args()
    report(args.output, args.draft)


if __name__ == "__main__":
    main()
