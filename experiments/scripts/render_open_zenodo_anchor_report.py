"""Render the public two-page report of the frozen Zenodo later-date evaluation."""

import argparse
import json
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import fitz
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.utils.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
V7 = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v7"
SOURCE = V7 / "zenodo_first_day_anchor_v1/summary_public.json"
OUTPUT = V7 / "report_zenodo_anchor_v1"
SOURCE_DIGEST = "1f58f8d8b952d4799d75ee4a66edb6e6454f124581608f620c32a8342dd4ba49"
CONTROL_NAMES = ("无校正", "沿用首日胸带值", "本人首日偏移", "他人六人组偏移", "逐一使用他人偏移")
CONTROL_KEYS = ("uncalibrated", "persistence", "personal", "pooled", "wrong_person")
MODELS = ("physical_optical", "optical", "fusion")
SWAPS = (("physical_optical", "optical", "物理光学换光学"),
         ("optical", "optical", "学习型光学换光学"),
         ("fusion", "optical", "融合换光学"), ("fusion", "eeg", "融合换脑电"))


def number(value):
    return f"{value:.2f}"


def interval(row, *, reverse=False):
    lo, hi = row["ci95_bpm"]
    if reverse:
        lo, hi = -hi, -lo
    return rf"[{lo:.2f},\,{hi:.2f}]"


def make_figure(output, evidence):
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    prop = font_manager.FontProperties(fname=font_path)
    effects = evidence["current_input_displacement"]
    fig, ax = plt.subplots(figsize=(6.85, 2.22), layout="constrained")
    names = []
    for row, (method, port, label) in enumerate(SWAPS):
        entry = effects[method][port]
        effect = entry["displaced_minus_personal"]
        mean = effect["mean_bpm"]
        limits = np.asarray(effect["ci95_bpm"])
        names.append(f"{label}（{entry['opportunities']} 对）")
        color = "#006B68" if port == "optical" else "#405963"
        ax.errorbar(mean, row, xerr=np.abs(limits - mean).reshape(2, 1), fmt="o", color=color,
                    capsize=3, markersize=4.8, linewidth=1.6, zorder=3)
    ax.axvline(0, color="#555555", lw=.8)
    ax.set_yticks(np.arange(len(names)), names, fontproperties=prop, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("替换输入的误差减真实输入的误差（次/分）", fontproperties=prop, fontsize=9.5)
    ax.set_xlim(-.6, 13.1)
    ax.set_ylim(3.65, -.65)
    ax.grid(axis="x", color="#DDE6E8", linewidth=.6)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    path = output / "figures/current_input_displacement.png"
    with BytesIO() as encoded:
        fig.savefig(encoded, format="png", dpi=240, facecolor="white")
        encoded.seek(0)
        with Image.open(encoded) as png:
            png.convert("RGB").save(path, dpi=(240, 240))
    plt.close(fig)
    return path


TEMPLATE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=18mm,top=17mm,bottom=18mm]{geometry}
\usepackage{fontspec,xeCJK,xcolor,graphicx,booktabs,tabularx,array,hyperref,amsmath}
\setmainfont{Liberation Sans}
\setCJKmainfont[BoldFont={Noto Sans CJK SC Bold}]{Noto Sans CJK SC}
\hypersetup{pdfencoding=auto,colorlinks=true,linkcolor=blue,urlcolor=blue,pdftitle={首日胸带测量能否改善后续日期的心率估计}}
\definecolor{ink}{HTML}{17262D}
\definecolor{teal}{HTML}{006B68}
\definecolor{muted}{HTML}{405963}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\setlength{\tabcolsep}{8pt}
\renewcommand{\arraystretch}{1.25}
\linespread{1.13}
\setlength{\emergencystretch}{2em}
\newcommand{\sect}[2]{\vspace*{1mm}{\color{teal}\small\bfseries #1}\par\vspace{2mm}{\color{ink}\LARGE\bfseries #2}\par\vspace{3mm}}
\newcommand{\labelp}[1]{\par\vspace{1mm}{\large\bfseries\color{teal}#1}\par}
\newcommand{\p}[1]{#1\par}
\newcommand{\src}[1]{\par\vfill\noindent\textcolor{teal}{\footnotesize 保留证据}\quad{\footnotesize\color{muted}#1}\par}
\pagestyle{plain}
\begin{document}
\sect{系统生理 · 后续日期评价}{首日偏移可校正光学心率，其他六人的组偏移误差更低}
\p{在同一批 7 名 Zenodo 参与者的 22 份后续记录上，物理光学的平均绝对误差由 \textbf{@RAW@} 降为 \textbf{@PERSONAL@} 次/分。取其他六人的首日偏移中位数时，误差为 \textbf{@GROUP@} 次/分。第二日结果曾用于提出假设，本次评价只使用第三日及以后首次读取的记录。}
\labelp{一次胸带测量如何用于后续预测}
\p{目标值是同一命名记录中独立 Polar 胸带的整份有效报告心率中位数。物理光学在各完整 30 秒窗用频谱与自相关评估 36 至 198 次/分的候选值，再取窗级估计的中位数。学习型光学与融合沿用此前在 9 人、36 份 CMx 胸电参考记录上选定并冻结的读出。后续日期的测量沿用同一特征及读出。}
\[
\widehat{r}^{\mathrm{cal}}_{i,d}
    = \widehat{r}_{i,d} + \bigl(r_{i,1}-\widehat{r}_{i,1}\bigr), \qquad d \geq 3 .
\]
\p{其中 $i$ 表示参与者，$d$ 是记录的日期序次。$r_{i,1}$ 是首日胸带中位数，$\widehat{r}_{i,d}$ 是当天未校正的估计。每个方法只用一次首日记录计算固定偏移。总体校正取排除本人后的六个偏移的中位数。错人校正逐一应用六个他人偏移，再在每份记录内平均六次绝对误差。首日持续对照直接沿用本人的首日胸带值。}
\labelp{物理光学与两个学习型读出的同臂对照}
\begin{center}\small
\begin{tabular}{lrrr}\toprule
平均绝对误差（次/分） & 物理光学 & 学习型光学 & 学习型融合 \\
各列比较的共同记录数 & @NPHYS@ & @NOPT@ & @NFUSE@ \\
\midrule
@ROWS@
\bottomrule\end{tabular}
\end{center}
\p{先在每名参与者内平均记录误差，再对 7 人等权。物理光学的本人校正比无校正降低 @DELTA@ 次/分（95\% 配对区间 $@DELTA_CI@$）。其他六人的总体校正比本人校正低 @POOL_DELTA@ 次/分（$@POOL_CI@$）。首日持续误差减去本人校正误差为 @PERSIST_DELTA@ 次/分，区间 $@PERSIST_CI@$ 跨零。两个学习模型的本人校正误差点估计也低于无校正，配对区间跨零。}
\src{\texttt{zenodo\_first\_day\_anchor\_v1/summary\_public.json}。SHA-256 前 16 位为 \texttt{@SHORT_SHA@}。完整身份见随附核验文件。}
\newpage
\sect{固定本人首日偏移 · 替换后续测量}{当前光学记录仍提供与对象匹配的心率信息}
\p{将当天的光学替换为其他人在相同日期序次的完整光学记录。融合另做单独替换脑电的比较。每次都保留目标记录、本人首日偏移与冻结读出，并在同一有效范围上计算正确输入和替换输入的误差。先平均每条记录的供体误差，然后按参与者汇总。}
\begin{center}\includegraphics[width=\linewidth]{figures/current_input_displacement.png}\end{center}\vspace{-2mm}
{\footnotesize\color{muted}图 1\quad 点为替换误差减正确输入误差，正值表示替换后恶化。括号为实际替换对数。区间以 7 名参与者为重采样单位，用 4,000 次配对自助法求 95\% 百分位区间。}\par
\p{物理光学换测量后，误差上升 @PHYS_SWAP@ 次/分（$@PHYS_CI@$）。学习型光学上升 @OPT_SWAP@ 次/分，融合换光学上升 @FUSION_OPT@ 次/分。融合换脑电的差值约为 @FUSION_EEG@ 次/分。物理和学习型光学各使用 @NOPT_SWAPPED@ 条有供体记录。融合各替换使用 @NFUSE_SWAPPED@ 条记录，三份文件的脑电恒定导致融合少了有效输入。唯一第六日没有同序次供体，该日仍纳入可用的光学主比较。}
\labelp{评价覆盖与解释}
\p{后续记录距离首日 @DAY_MIN@ 至 @DAY_MAX@ 天，中位 @DAY_MED@ 天。在七人共有的第三至第五日共 @N_COMMON@ 份记录上，物理光学的无校正、本人校正及组校正分别为 @SHARED_RAW@、@SHARED_OWN@ 及 @SHARED_GROUP@ 次/分，点估计保持相同排序。}
\p{矩阵时长减去胸带记录时长的中位数为 @SPAN_MED@ 秒，最大绝对差为 @SPAN_MAX@ 秒。Polar 报告更新间隔的中位数为 @HR_UPDATE@ 秒。所有参考均来自同名文件各自的记录区间。结果支持用正确当天光学估计这批人的设备摘要。组偏移已达到更低误差，个体偏移的特异收益仍待验证。}
\src{来源选择和首日偏移在读取后续测量前冻结。\href{https://zenodo.org/records/17735692}{Zenodo 17735692（CC BY 4.0）}。所属代码、合同、预测时序和完整摘要校验值见核验文件。}
\end{document}
"""


def make_text(evidence):
    main = evidence["primary"]["all_later"]
    pairing = evidence["paired_alternative_minus_personal"]["all_later"]["physical_optical"]
    shared = evidence["primary"]["shared_3_to_5"]["physical_optical"]
    timing = evidence["timing"]
    displaced = evidence["current_input_displacement"]
    rows = "\n".join(" & ".join((name, *(number(main[model][key]["mean_bpm"]) for model in MODELS))) + r" \\"
                     for name, key in zip(CONTROL_NAMES, CONTROL_KEYS, strict=True))

    def reduction(model, port):
        return displaced[model][port]["displaced_minus_personal"]

    fields = dict(
        RAW=number(main["physical_optical"]["uncalibrated"]["mean_bpm"]),
        PERSONAL=number(main["physical_optical"]["personal"]["mean_bpm"]),
        GROUP=number(main["physical_optical"]["pooled"]["mean_bpm"]),
        NPHYS=main["physical_optical"]["personal"]["records"], NOPT=main["optical"]["personal"]["records"],
        NFUSE=main["fusion"]["personal"]["records"], ROWS=rows,
        DELTA=number(pairing["uncalibrated"]["mean_bpm"]), DELTA_CI=interval(pairing["uncalibrated"]),
        POOL_DELTA=number(-pairing["pooled"]["mean_bpm"]), POOL_CI=interval(pairing["pooled"], reverse=True),
        PERSIST_DELTA=number(pairing["persistence"]["mean_bpm"]), PERSIST_CI=interval(pairing["persistence"]),
        SHORT_SHA=SOURCE_DIGEST[:16], PHYS_SWAP=number(reduction("physical_optical", "optical")["mean_bpm"]),
        PHYS_CI=interval(reduction("physical_optical", "optical")),
        OPT_SWAP=number(reduction("optical", "optical")["mean_bpm"]),
        FUSION_OPT=number(reduction("fusion", "optical")["mean_bpm"]),
        FUSION_EEG=number(reduction("fusion", "eeg")["mean_bpm"]),
        NOPT_SWAPPED=reduction("optical", "optical")["records"], NFUSE_SWAPPED=reduction("fusion", "eeg")["records"],
        DAY_MIN=int(timing["days_since_anchor"]["min"]), DAY_MAX=int(timing["days_since_anchor"]["max"]),
        DAY_MED=f"{timing['days_since_anchor']['median']:.1f}", N_COMMON=shared["personal"]["records"],
        SHARED_RAW=number(shared["uncalibrated"]["mean_bpm"]), SHARED_OWN=number(shared["personal"]["mean_bpm"]),
        SHARED_GROUP=number(shared["pooled"]["mean_bpm"]), SPAN_MED=f"{timing['duration_difference_s']['median']:+.2f}",
        SPAN_MAX=number(max(abs(timing["duration_difference_s"][key]) for key in ("min", "max"))),
        HR_UPDATE=f"{timing['polar_update_median_s']['median']:.3f}",
    )
    text = TEMPLATE
    for key, value in fields.items():
        text = text.replace(f"@{key}@", str(value))
    return text


def verify(output):
    file = output / "report.pdf"
    pages = []
    with fitz.open(file) as doc:
        if len(doc) != 2:
            raise ValueError(f"expected exactly two authored pages, found {len(doc)}")
        for page in doc:
            words = page.get_text("words")
            text_bounds = fitz.Rect(min(w[0] for w in words), min(w[1] for w in words),
                                    max(w[2] for w in words), max(w[3] for w in words))
            cjk = sum("\u4e00" <= c <= "\u9fff" for c in page.get_text())
            if cjk < 300 or not fitz.Rect(39, 32, 560, 830).contains(text_bounds):
                raise ValueError(f"searchable text is missing or clipped on page {page.number + 1}: {text_bounds}")
            ppi = []
            for picture in page.get_images():
                for rect in page.get_image_rects(picture[0]):
                    effective = round(picture[2] * 72 / rect.width)
                    if not 200 <= effective <= 300 or not fitz.Rect(48, 43, 549, 780).contains(rect):
                        raise ValueError(f"bitmap bounds or resolution at page {page.number + 1}")
                    ppi.append(effective)
            pages.append(dict(page=page.number + 1, text_bounds=list(text_bounds), searchable_chinese=cjk, bitmap_ppi=ppi))
        all_text = "".join(page.get_text() for page in doc)
        if any(word not in all_text for word in ("9.24", "7.05", "5.32", "756.21", "4,000", "cal")):
            raise ValueError("PDF body or formula is missing expected searchable content")
    records = subprocess.check_output(["pdfimages", "-list", str(file)], text=True).splitlines()[2:]
    if len(records) != 1 or sum(len(page["bitmap_ppi"]) for page in pages) != 1:
        raise ValueError("expected one directly embedded aggregate PNG")
    return dict(status="passed", pages=pages, pdfimages_rows=records, pdf_sha256=file_sha256(file))


def build(output=OUTPUT):
    if file_sha256(SOURCE) != SOURCE_DIGEST:
        raise ValueError("the cited retained Zenodo anchor evidence changed")
    if (output / "verification.json").exists():
        raise FileExistsError("use a fresh output directory to preserve the already verified report")
    evidence = json.loads(SOURCE.read_text())
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    figure = make_figure(output, evidence)
    tex = output / "report.tex"
    tex.write_text(make_text(evidence), encoding="utf-8")
    with TemporaryDirectory() as temporary:
        compile_cmd = ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "-output-directory", temporary, tex.name]
        subprocess.run(compile_cmd, cwd=output, check=True, stdout=subprocess.PIPE)
        (output / "report.pdf").write_bytes((Path(temporary) / "report.pdf").read_bytes())
    audit = verify(output)
    audit.update(tex_sha256=file_sha256(tex), evidence={
        str(SOURCE.relative_to(V7)): SOURCE_DIGEST,
        "frozen_contract_sha256": evidence["contract_sha256"],
        "external_selection_sha256": evidence["external_selection_sha256"],
        "source_checkpoint_sha256": evidence["source_checkpoint_sha256"],
        "first_day_offsets_sha256": evidence["first_day_offsets_sha256"],
        "pre_reference_predictions_sha256": evidence["pre_reference_predictions_sha256"],
    }, figures={str(figure.relative_to(output)): file_sha256(figure)})
    (output / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    build(parser.parse_args().output.resolve())
