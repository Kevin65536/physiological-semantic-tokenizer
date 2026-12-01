"""Render the three-page Chinese report from the frozen v8 latency evidence."""

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import fitz
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from PIL import Image

from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
V8 = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v8"
RUN = V8 / "visuomotor_latency_v1_1"
OUTPUT = V8 / "report_visuomotor_latency_v1_1/export_v2"
EVIDENCE_SHA = {
    "summary_public.json": "8a0a9a61a0a8aacd7921167cef20724f73e3ea5bed42306e77e839fc4795eb49",
    "prepared_receipt.json": "f5ca89012111fa5374776a95c23ac225976945128ce935e04c87d4d5438b4441",
    "latency_verification_public.json": "ffb6745414188345e9ff6b96c5edec04b6649f11d6587afc1dc47134004d1574",
}
PORTS = ("task_history", "eeg", "optical", "interaction")
SOURCES = (("within_person", "同人", "#006B68", "o"), ("other_person", "异人", "#405963", "s"))
SWAPS = (("eeg", "换脑电"), ("optical", "换光学"), ("both", "双端都换"))


def interval(row):
    low, high = row["ci95_ms"]
    return rf"[{low:.2f},\,{high:.2f}]"


def mean(row):
    return f"{row['mean_ms']:.2f}"


def table_row(fields):
    return " & ".join(map(str, fields)) + r" \\"


def load_evidence():
    for name, expected in EVIDENCE_SHA.items():
        if file_sha256(RUN / name) != expected:
            raise ValueError(f"retained visuomotor evidence has changed: {name}")
    summary = json.loads((RUN / "summary_public.json").read_text())
    replay = json.loads((RUN / "latency_verification_public.json").read_text())
    if (summary["status"] != "completed" or summary["selected_dual"] != "interaction"
            or summary["selected_single"] != "optical" or replay["status"] != "verified"
            or replay["fit_summary_sha256"] != EVIDENCE_SHA["summary_public.json"]
            or summary["prepared_receipt_sha256"] != EVIDENCE_SHA["prepared_receipt.json"]):
        raise ValueError("the score, readout selection, or independent replay has changed")
    return summary, replay


def make_figure(output, summary):
    data = summary["assessment"]["all"]["substitutions"]
    font = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig, ax = plt.subplots(figsize=(6.85, 2.71), layout="constrained")
    labels = []
    for offset, (population, name, color, marker) in enumerate(SOURCES):
        for index, (port, label) in enumerate(SWAPS):
            effect = data[population][port]["wrong_minus_true"]
            point = effect["mean_ms"]
            lo, hi = effect["ci95_ms"]
            y = 3.35 * offset + index
            ax.errorbar(point, y, xerr=[[point-lo], [hi-point]], fmt=marker, color=color,
                        capsize=3, markersize=4.5, linewidth=1.35, zorder=4)
            ax.text(4.93, y, f"{point:+.2f}  [{lo:.2f}, {hi:.2f}]", va="center", fontsize=8)
            labels.append((y, f"{name} · {label}（{effect['trials']:,}）"))
    ax.axvline(0, color="#343B40", lw=.75)
    ax.axhline(2.67, color="#DAE5E5", lw=.7)
    ax.set_yticks([y for y, _ in labels], [label for _, label in labels], fontproperties=font, fontsize=8.8)
    ax.set_xticks(range(0, 5))
    ax.set(xlim=(-.68, 7.25), ylim=(5.9, -.57))
    ax.set_xlabel("替换输入后的误差增量（毫秒）", fontproperties=font, fontsize=9.3)
    ax.grid(axis="x", color="#E0E9E9", linewidth=.55)
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(axis="y", length=0)
    with BytesIO() as encoded:
        fig.savefig(encoded, format="png", dpi=240, facecolor="white")
        encoded.seek(0)
        with Image.open(encoded) as png:
            png.convert("RGB").save(output, dpi=(240, 240))
    plt.close(fig)


def anonymous_examples():
    cases_path = RUN / "example_trials_local.json"
    predictions_path = RUN / "assessment_predictions_local.csv"
    selections = json.loads(cases_path.read_text())
    with predictions_path.open(newline="") as stream:
        rows = {int(row["trial_row"]): row for row in csv.DictReader(stream)
                if int(row["trial_row"]) in selections.values()}
    with (RUN / "trials_local.csv").open(newline="") as stream:
        conditions = {int(row["trial_row"]): (row["block"], row["difficulty"]) for row in csv.DictReader(stream)
                      if int(row["trial_row"]) in selections.values()}
    names = (("fixed", "固定顺序首条"), ("seeded", "固定种子抽取"), ("difficult", "融合误差最大"))
    anonymous = []
    for key, name in names:
        location = selections[key]
        row = rows[location]
        if row["evaluation_support"] != "True":
            raise ValueError("report cases must be within the frozen assessment support")
        block, difficulty = conditions[location]
        reference = 1000 * float(row["rt1_s"])
        forecasts = {port: 1000 * float(row[port]) for port in PORTS}
        anonymous.append(dict(rule=key, label=name, block=int(block), difficulty=difficulty, reference_ms=reference,
                              forecasts_ms=forecasts, dual_absolute_error_ms=abs(reference - forecasts["interaction"])))
    identity = {ref.name: file_sha256(ref) for ref in (cases_path, predictions_path)}
    return anonymous, identity


TEMPLATE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=18mm,top=17mm,bottom=18mm]{geometry}
\usepackage{fontspec,xeCJK,xcolor,graphicx,booktabs,tabularx,array,hyperref,amsmath}
\setmainfont{Liberation Sans}
\setCJKmainfont[BoldFont={Noto Sans CJK SC Bold}]{Noto Sans CJK SC}
\hypersetup{pdfencoding=auto,colorlinks=true,urlcolor=blue,pdftitle={视觉操纵杆反应时的脑电与近红外预测}}
\definecolor{ink}{HTML}{17262D}
\definecolor{teal}{HTML}{006B68}
\definecolor{muted}{HTML}{405963}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\setlength{\tabcolsep}{6.5pt}
\renewcommand{\arraystretch}{1.20}
\linespread{1.12}
\setlength{\emergencystretch}{2em}
\newcommand{\sect}[2]{\vspace*{1mm}{\color{teal}\small\bfseries #1}\par\vspace{2mm}{\color{ink}\LARGE\bfseries #2}\par\vspace{2.5mm}}
\newcommand{\labelp}[1]{\par\vspace{1mm}{\large\bfseries\color{teal}#1}\par}
\newcommand{\src}[1]{\par\vfill\noindent\textcolor{teal}{\footnotesize 保留证据}\quad{\footnotesize\color{muted}#1}\par}
\pagestyle{plain}
\begin{document}
\sect{视觉—操纵杆任务 · 连续反应时}{融合较任务与历史基线低 0.94 毫秒，区间跨零}
在 10 名未参与训练的受试者、3,086 个共同可评分试次上，融合的平均绝对误差为 \textbf{@DUAL@ 毫秒}，任务与历史基线为 \textbf{@BASE@ 毫秒}。配对改善为 @DELTA@ 毫秒（95\% 区间 $@DELTA_CI@$）。相比训练折选出的光学单端，改善为 @OPT_DELTA@ 毫秒（$@OPT_CI@$）。与外部误差最低的单端脑电相差 @EEG_DELTA@ 毫秒（$@EEG_CI@$）。这些区间均跨零，双端互补的主端点未通过预定判据。
\labelp{给定任务后，测试两种时间尺度的传感器增量}
各模型共享固定或随机目标条件、目标位置、刺激间隔、区组和进度，以及本区组已完成的最近反应。目标位置为给定的任务设计变量。历史只纳入在后述位置码之前 1 秒已经结束的试次，使用上一有效反应时、最近至多三次中位数及个数。直接沿用历史的两种基线在缺少历史的 @FALLBACK@ 个试次使用训练组同难度中位数。
脑电在 2 秒内计算左右运动区与后部预定头皮电极的频带对数功率（4–7、8–12、13–24 Hz）及左右差，共 12 项。光学在 12 秒内比较前、后两组探头的两种原生波长，各取相对光密度的末段与初段中位数差及斜率，共 8 项。每条光路与波长用前 3 秒强度中位数作参照，$d(t)=\log[I_{\mathrm{ref}}/I(t)]$，正值表示收到的光更弱。该坐标保留原生强度的相对变化。
\labelp{相同试次上的外部平均绝对误差}
\begin{center}\small
\begin{tabular}{lr@{\hspace{12mm}}lr}\toprule
估计方法 & 毫秒 & 估计方法 & 毫秒 \\
\midrule
@MAE_ROWS@
\bottomrule\end{tabular}
\end{center}
任务与历史模型比直接沿用最近三次中位数低 @HISTORY_DELTA@ 毫秒（$@HISTORY_CI@$）。岭回归拟合反应时的自然对数，预测变回毫秒评分。12 名训练者按人分三折选正则、单端及融合。交互项为两端各前两个训练主成分的四个乘积。容量对照在同一双端加性模型上增加同一端四个分正负的二次项。先按区组内试次求平均绝对误差，再对各人的区组取平均，最后对人等权。95\% 配对区间由按人重采样 4,000 次求得。
\src{\texttt{summary\_public.json} 与 \texttt{latency\_verification\_public.json}。SHA-256 前 16 位分别为 \texttt{@FIT_SHA@}、\texttt{@VERIFY_SHA@}。}
\newpage
\sect{同区组及任务条件比较 · 冻结读出}{换人的脑电影响更大，同人的生理替换差值接近零}
对同一融合模型，用同区组、难度、目标且进度接近的观测替换特征。进度差不超过区组长度的 15\%，以最小进度差优先，其次是刺激间隔差。同人供体与原试次非相邻，两个仪器的原生窗口分别互不重叠。异人供体来自同一评估组。固定当前试次的任务、历史和评分目标，分别替换脑电、光学或两端。
\begin{center}\includegraphics[width=\linewidth]{figures/donor_error.png}\end{center}\vspace{-2mm}
{\footnotesize\color{muted}图 1\quad 点为同一批试次上替换输入减正确输入的绝对误差，正值表示替换后恶化。括号为配对试次数，同人及异人均覆盖 10 人。区间为按人重采样的 95\% 配对区间。}\par
异人脑电替换使误差上升 @OTHER_EEG@ 毫秒，异人光学替换差值为 @OTHER_OPT@ 毫秒。同人双端替换仅上升 @WITHIN_BOTH@ 毫秒且区间跨零。异人结果支持存在与参与者匹配的脑电信息。同人结果尚未检出对当前单次试验特异的双端信息。供体进度差中位数同人为 2.34 个百分点，异人为 0。
\labelp{两个区组与两种目标条件}
\begin{center}\small
\begin{tabular}{lrr rrrr l}\toprule
范围 & 人数 & 试次 & 任务与历史 & 加脑电 & 加光学 & 双端交互 & 配对改善（95\% 区间） \\
\midrule
@STRATA_ROWS@
\bottomrule\end{tabular}
\end{center}
{\footnotesize\color{muted}表内误差与差值均为毫秒。改善为任务与历史的误差减去双端交互的误差。各行使用该组共同可评分试次。两种难度在每个区组内按固定、随机顺序呈现，区组与难度的结果是同一冻结模型的描述性比较。}\par
\src{\texttt{summary\_public.json} 中分层误差与配对替换。供体先于当前试次标签登记。}
\newpage
\sect{来源、时标与实例}{按原生事件核对观察窗口及有效分母}
从来源发布的前 24 个编号预定奇数训练、偶数评估。每人只评价第 2、5 区组，每区组 172 次。v1 只接收 34 列脑电格式，外部共同分母为零。v1.1 接收原生少一个未使用 M1 电极的 33 列格式，沿用原定 12 导及模型。两名评估者缺原始行为文件，计 688 个试次。另外两个区组分别因脑电区组边界异常和光学共享锚点不足无法双端评分。训练组一块因脑电目标身份异常无法匹配。
\begin{center}\small
\begin{tabular}{lrrrrrr}\toprule
分组 & 计划（人） & 计划试次 & 有效行为 & 脑电可用 & 光学可用 & 三者共同（人） \\
\midrule
@COVERAGE_ROWS@
\bottomrule\end{tabular}
\end{center}
独立目标采用发布的操纵杆启动反应时 $\mathrm{Rt1}$。作者主程序将首次显示后的缓冲时间与操纵杆越阈耗时相加。作者论文将启动阈值描述为中立半径的 20\%，公开函数使用设备坐标径向位移超过 500，二者的换算未知。原生 249 表示无响应，对应 MAT 中约 999 秒的占位。训练有 38 次、评估有 10 次无响应，评估另有 1 次无法配对。评分只采用原生有响应且有限的 $0 < \mathrm{Rt1}\leq 2.2$ 秒。
\labelp{先显示目标，随后写入目标位置码}
作者脚本在首次显示时发送包含刺激间隔及左右侧的标记，随后返回注视并发送 81–86 位置码。以这个较晚的电标为零点，脑电（500 Hz）取 $[-2.5,-0.5)$ 秒，光学（10 Hz）取 $[-13,-1)$ 秒。只用较早区组的共同按键标记估计两机时钟映射，当前区组的标记仅用来检查。外部合格区组的最大区组内第 95 百分位时差为 @CLOCK_P95@ 毫秒。
@TIMING_AUDIT@
\labelp{三条匿名外部实例}
\begin{center}\small
\begin{tabular}{llrrrrr}\toprule
选取方式 & 条件 & 实测 & 任务与历史 & 加脑电 & 加光学 & 双端交互 \\
\midrule
@CASE_ROWS@
\bottomrule\end{tabular}
\end{center}
表内为毫秒。固定例取共同评价顺序第一条，随机例使用种子 2602 抽取，困难例取融合绝对误差最大的合法试次。困难例的融合误差为 @HARD_ERROR@ 毫秒，揭示该读出对极慢反应的低估。
\src{\href{https://doi.org/10.1038/s41597-024-04227-7}{作者论文} · \href{https://osf.io/cfdsz/}{OSF 原始发布} · \href{https://github.com/Chenguang918/visuomotor/blob/dd564e39cbd9be7a5a707d7bee317309f3c69318/STIM/SlowStim6Samp5_fly1_MAIN.m\#L431-L471}{作者触发程序} · \href{https://github.com/Chenguang918/visuomotor/blob/dd564e39cbd9be7a5a707d7bee317309f3c69318/STIM/joystick2beh.m}{操纵杆阈值程序}。完整收据与示例规则见随附核验。}
\end{document}
"""

TIMING = V8 / "visuomotor_stimulus_timing_audit_v1/summary_public.json"
TIMING_SHA = "477a42c6e18844b9631a67106e7e20bc080c936f57a769dc4af05fd52707ec37"


def stimulus_audit(summary):
    if file_sha256(TIMING) != TIMING_SHA:
        raise ValueError("retained first-display marker audit changed")
    joined = json.loads(TIMING.read_text())["joint_scored_windows"]
    train_n = summary["coverage"]["train"]["all"]["joint_common"]
    assessment_n = summary["coverage"]["assessment"]["all"]["joint_common"]
    if (joined["retained_trials"] != train_n + assessment_n or joined["pairing"]["ambiguous_onset_code"] != 1
            or any(joined[name]["at_or_after_display_code"] for name in ("eeg", "optical"))):
        raise ValueError("timing audit has a different coverage or timing outcome")
    delta = joined["position_marker_minus_display_code_ms"]
    eeg = round(joined["eeg"]["margin_ms"]["minimum"])
    optical = round(joined["optical_margin_after_max_block_anchor_error_ms"]["minimum"])
    return (f"原生事件审计核实 {joined['pairing']['paired']:,}/{joined['retained_trials']:,} 个共同评分试次"
            f"（外部 {assessment_n-1:,}/{assessment_n:,}）。两标记相距 {delta['minimum']:.0f}–{delta['maximum']:.0f} 毫秒。"
            f"在可唯一配对行，窗口末端至少领先首次显示码 {eeg} 毫秒（脑电）和约 {optical} 毫秒"
            "（光学，扣除同区组最大锚点残差）。一条外部试次有多个显示候选，评分分母沿用冻结规则。"
            "首次显示码由程序发出。")


def make_text(summary, replay, examples):
    primary = summary["assessment"]["all"]
    history = replay["assessment"]["all"]
    improvements = history["improvement_of_dual"]
    coverage = [summary["coverage"][split]["all"] for split in ("train", "assessment")]
    mae = primary["model_mae_ms"]
    metric_pairs = (("直接沿用上一反应", history["mae"]["previous_rt_s"], "任务与历史", mae["task_history"]),
                    ("直接沿用最近三次中位数", history["mae"]["median_last_three_rt_s"], "加脑电", mae["eeg"]),
                    ("双端加性", mae["additive"], "加光学（训练所选单端）", mae["optical"]),
                    ("双端加性及脑电二次项", mae["within_eeg"], "双端交互（训练所选融合）", mae["interaction"]),
                    ("双端加性及光学二次项", mae["within_optical"], "", None))
    mae_rows = [table_row((left, mean(left_metric), right, mean(right_metric) if right_metric else ""))
                for left, left_metric, right, right_metric in metric_pairs]
    strata_rows = []
    strata = (("block_2", "区组 2"), ("block_5", "区组 5"), ("difficulty_easy", "固定目标"),
              ("difficulty_hard", "随机目标"))
    for key, label in strata:
        entry = summary["assessment"][key]
        methods = entry["model_mae_ms"]
        gain = entry["improvement_of_dual"]["task_history"]
        strata_rows.append(table_row((label, gain["people"], f"{gain['trials']:,}",
                                      *(mean(methods[port]) for port in PORTS),
                                      rf"${gain['mean_ms']:+.2f}\;{interval(gain)}$")))
    coverage_rows = []
    for name, group in zip(("训练", "评估"), coverage, strict=True):
        counts = (group["planned"], group["scored_outcome"], group["eeg_available"], group["optical_available"])
        coverage_rows.append(table_row((name, group["people"], *(f"{count:,}" for count in counts),
                                        f"{group['joint_common']:,}（{group['joint_people']}）")))
    case_rows = []
    for row in examples:
        condition = "固定" if row["difficulty"] == "easy" else "随机"
        case_rows.append(table_row((row["label"], condition, f"{row['reference_ms']:.2f}",
                                     *(f"{row['forecasts_ms'][port]:.2f}" for port in PORTS))))
    donor = primary["substitutions"]
    fields = dict(
        DUAL=mean(mae["interaction"]), BASE=mean(mae["task_history"]),
        DELTA=mean(improvements["task_history"]), DELTA_CI=interval(improvements["task_history"]),
        EEG_DELTA=mean(improvements["eeg"]), EEG_CI=interval(improvements["eeg"]),
        OPT_DELTA=mean(improvements["optical"]), OPT_CI=interval(improvements["optical"]),
        FALLBACK=history["fallbacks_used"]["previous_rt_s"], MAE_ROWS="\n".join(mae_rows),
        HISTORY_DELTA=mean(history["improvement_of_learned_task"]["median_last_three_rt_s"]),
        HISTORY_CI=interval(history["improvement_of_learned_task"]["median_last_three_rt_s"]),
        FIT_SHA=EVIDENCE_SHA["summary_public.json"][:16],
        VERIFY_SHA=EVIDENCE_SHA["latency_verification_public.json"][:16],
        OTHER_EEG=mean(donor["other_person"]["eeg"]["wrong_minus_true"]),
        OTHER_OPT=mean(donor["other_person"]["optical"]["wrong_minus_true"]),
        WITHIN_BOTH=mean(donor["within_person"]["both"]["wrong_minus_true"]),
        STRATA_ROWS="\n".join(strata_rows), COVERAGE_ROWS="\n".join(coverage_rows),
        CLOCK_P95=f"{1000 * summary['native_timing']['assessment']['max_block_p95_residual_s']:.1f}",
        TIMING_AUDIT=stimulus_audit(summary), CASE_ROWS="\n".join(case_rows),
        HARD_ERROR=f"{examples[-1]['dual_absolute_error_ms']:,.2f}",
    )
    text = re.sub(r"@([A-Z0-9_]+)@", lambda field: str(fields[field[1]]), TEMPLATE)
    return text


def verify(output):
    pdf = output / "report.pdf"
    pages = []
    with fitz.open(pdf) as doc:
        if len(doc) != 3:
            raise ValueError(f"expected three authored pages, found {len(doc)}")
        for page in doc:
            words = page.get_text("words")
            bounds = fitz.Rect(min(w[0] for w in words), min(w[1] for w in words),
                               max(w[2] for w in words), max(w[3] for w in words))
            chinese = sum("\u4e00" <= char <= "\u9fff" for char in page.get_text())
            if chinese < 280 or not fitz.Rect(39, 32, 560, 831).contains(bounds):
                raise ValueError(f"searchable text missing or clipped on page {page.number+1}: {bounds}")
            images = []
            for image in page.get_images():
                for rect in page.get_image_rects(image[0]):
                    ppi = round(image[2] * 72 / rect.width)
                    if not 200 <= ppi <= 300 or not fitz.Rect(48, 43, 550, 780).contains(rect):
                        raise ValueError(f"incorrect bitmap bounds or resolution on page {page.number+1}")
                    images.append(ppi)
            pages.append(dict(page=page.number+1, text_bounds=list(bounds), searchable_chinese=chinese, bitmap_ppi=images))
        full_text = "".join(page.get_text() for page in doc)
        if any(value not in full_text for value in ("62.87", "61.93", "999", "7,003/7,004", "81–86", "1,653.46")):
            raise ValueError("expected source facts are missing from searchable text")
    embedded = subprocess.check_output(["pdfimages", "-list", str(pdf)], text=True).splitlines()[2:]
    if len(embedded) != 1 or [bool(page["bitmap_ppi"]) for page in pages] != [False, True, False]:
        raise ValueError("expected a single aggregate bitmap on the second page")
    return dict(status="passed", pages=pages, pdfimages_rows=embedded, pdf_sha256=file_sha256(pdf))


def build(output):
    if (output / "verification.json").exists():
        raise FileExistsError("use a fresh output directory to preserve the verified report")
    summary, replay = load_evidence()
    examples, local_inputs = anonymous_examples()
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    figure = figures / "donor_error.png"
    make_figure(figure, summary)
    tex = output / "report.tex"
    tex.write_text(make_text(summary, replay, examples), encoding="utf-8")
    with TemporaryDirectory() as temporary:
        compile_cmd = ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "-output-directory", temporary, tex.name]
        subprocess.run(compile_cmd, cwd=output, check=True)
        (output / "report.pdf").write_bytes((Path(temporary) / "report.pdf").read_bytes())
    check = verify(output)
    check.update(experiment_id=summary["experiment_id"], renderer_sha256=file_sha256(__file__),
                 retained_evidence_sha256={**EVIDENCE_SHA, "first_display_marker_audit_public.json": TIMING_SHA},
                 local_example_evidence_sha256=local_inputs, anonymous_examples=examples,
                 report_tex_sha256=file_sha256(tex), figure_sha256={figure.name: file_sha256(figure)})
    (output / "verification.json").write_text(json.dumps(check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output / "report.pdf"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    print(build(parser.parse_args().output.resolve()))
