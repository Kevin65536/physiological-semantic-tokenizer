"""Produce the two-page public report of the frozen v9 optical FIR."""

import argparse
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
V9 = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v9"
RUN = V9 / "visuomotor_optical_fir_v1"
OUTPUT = V9 / "report_visuomotor_optical_fir_v1/export_v2"
EVIDENCE = {
    "summary_public.json": "8e4a9a4385a07f67a5fc5da36df7f61a8e9b050730d8476c765d721e9c87184b",
    "independent_verification_public.json": "cbcf79460a51c5d19ec73d2375e9b44ba0ab9d79157ea889d649547e2e09eec5",
}
WAVES = (("low", "低波长", "#007468", "o"), ("high", "高波长", "#895021", "s"))


def interval(row, mul=1., physical="od"):
    lo, hi = row[f"ci95_{physical}"]
    return rf"[{lo*mul:.2f},\,{hi*mul:.2f}]"


def typed_row(body):
    return " & ".join(map(str, body)) + r" \\"


def save_bitmap(figure, filename):
    with BytesIO() as encoded:
        figure.savefig(encoded, format="png", dpi=240, facecolor="white")
        encoded.seek(0)
        with Image.open(encoded) as exported:
            exported.convert("RGB").save(filename, dpi=(240, 240))
    plt.close(figure)


def make_figure(output, study):
    font = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig, ax = plt.subplots(figsize=(6.85, 2.09), layout="constrained")
    for key, label, color, marker in WAVES:
        selected = study["wavelengths"][key]["source_fit"]["signed"]["signed_display_fir_od"]
        ax.stairs([1000 * coeff for coeff in selected], study["fir_edges_s"], color=color, linewidth=1.7,
                  label=label, linestyle="-" if marker == "o" else "--")
    ax.axvspan(4, 8, color="#E5F0EE", zorder=-1)
    ax.axhline(0, color="#4A555C", lw=.75)
    ax.set_xlabel("相对首次显示码的时延（秒）", fontproperties=font, fontsize=9.2)
    ax.set_ylabel("左减右系数（千分之一 OD）", fontproperties=font, fontsize=9.1)
    ax.set_xticks(study["fir_edges_s"])
    ax.set_xlim(-.15, 16.15)
    ax.tick_params(labelsize=8.5)
    ax.legend(loc="upper right", frameon=False, prop=font)
    ax.spines[["top", "right"]].set_visible(False)
    save_bitmap(fig, output / "source_fir.png")

    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.02), layout="constrained")
    for wave, (key, label, color, marker) in enumerate(WAVES):
        record = study["wavelengths"][key]["erp_gain"]["metrics"]
        for graph, term, factor in zip(axes, ("posterior_vs_signed", "posterior_vs_frozen_swap"), (1000, 100000), strict=True):
            stat = record[term]
            point = stat["mean_od"] * factor
            lo, hi = [v * factor for v in stat["ci95_od"]]
            graph.errorbar(point, wave, xerr=[[point-lo], [hi-point]], fmt=marker, color=color,
                           capsize=3.1, linewidth=1.45, markersize=5)
    labels = ("已知方向模型 − 加同试次脑电", "换同人错试次脑电 − 加同试次脑电")
    for graph, name, unit in zip(axes, labels, ("千分之一 OD", "十万分之一 OD"), strict=True):
        graph.axvline(0, color="#4A555C", lw=.75)
        graph.set_ylim(1.51,-.51)
        graph.set_yticks((0, 1), ("低波长", "高波长"), fontproperties=font, fontsize=8.7)
        graph.tick_params(axis="x", labelsize=8.5)
        graph.set_title(name, fontproperties=font, fontsize=9.6)
        graph.set_xlabel(f"平均绝对误差差值（{unit}）", fontproperties=font, fontsize=8.6)
        graph.grid(axis="x", color="#E5ECEB", lw=.55)
        graph.spines[["top", "right"]].set_visible(False)
    save_bitmap(fig, output / "eeg_controls.png")


TEMPLATE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=18mm,top=17mm,bottom=18mm]{geometry}
\usepackage{fontspec,xeCJK,xcolor,graphicx,booktabs,tabularx,array,hyperref,amsmath}
\setmainfont{Liberation Sans}
\setCJKmainfont[BoldFont={Noto Sans CJK SC Bold}]{Noto Sans CJK SC}
\hypersetup{pdfencoding=auto,colorlinks=true,urlcolor=blue,pdftitle={视觉目标方向与后部光学衰减}}
\definecolor{ink}{HTML}{17262D}
\definecolor{teal}{HTML}{006B68}
\definecolor{muted}{HTML}{405963}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{5.4pt}
\renewcommand{\arraystretch}{1.21}
\linespread{1.11}
\setlength{\emergencystretch}{2em}
\newcommand{\sect}[2]{\vspace*{1mm}{\color{teal}\small\bfseries #1}\par\vspace{1.5mm}{\color{ink}\LARGE\bfseries #2}\par\vspace{1.5mm}}
\newcommand{\labelp}[1]{\par\vspace{.5mm}{\large\bfseries\color{teal}#1}\par}
\newcommand{\captionp}[1]{{\footnotesize\color{muted}#1}\par}
\newcommand{\src}[1]{\par\vfill\noindent\textcolor{teal}{\footnotesize 保留证据}\quad{\footnotesize\color{muted}#1}\par}
\pagestyle{plain}
\begin{document}
\sect{真实视觉搜索 · 后部原生近红外}{已知目标方向未降低留出光学误差}
在 @NHELD@ 名留出者、@BHELD@ 个区组上，加入真实目标方向后，低波长平均绝对误差从 @BASE_LO@ 升到 @SIDE_LO@，高波长从 @BASE_HI@ 升到 @SIDE_HI@。按人、区组、镜像高度约束的 39 次重排给出双波长合并 $p=@JOINT_P@$。在三组光路上分别重拟合，两个波长的方向项均未降低误差。
\labelp{观测对象与重叠事件}
使用 OSF 视觉—操纵杆任务较难部分。计划 22 人、44 个区组、5,676 个试次，沿用 12 训练人、10 留出人的划分。实际纳入 11 训练人、21 区组和 9 留出人、16 区组。三块时钟或边界不足，另四块在两个波长均只剩一对可用后部光路。
三对原生后部左右路径为 36/40、37/39、41/44。每光路每波长取首次难目标前 $[-8,-1)$ 秒的强度中位数 $I_{0}$ 作参照。相对光密度为 $\log(I_0/I)$。先逐对用左减右，再对同刻至少两对有效值等权平均。正值表示左侧相对衰减更多。按早期区组估计的仪器时钟映射，在原生 10 Hz 网格取值。仅评价难任务，开头 16 秒和歧义事件所及时间被剔除。
形状由首次显示码后的八个 2 秒时延箱表示。同一时点对多个已发生事件的贡献求和。基线已具备无方向的显示、镜像高度、区组趋势、名义起手、原生最终响应码，以及前部与后部光学共模。方向项按右目标 $+1$、左目标 $-1$ 加权。正则由训练人三折选择，随后冻结读出。先对区组内连续时点等权，再对各人的区组和参与者分别取平均。
\begin{center}\includegraphics[width=\linewidth]{figures/source_fir.png}\end{center}\vspace{-2mm}
\captionp{图 1\quad 曲线为训练组拟合的已知方向系数，每一台阶覆盖 2 秒。阴影是预定的 4–8 秒区间。两波长在该区间的方向系数为 @AMP_LO@、@AMP_HI@ 千分之一 OD。留出投影的配对区间均跨零。}
\begin{center}\small
\begin{tabular}{lrrr l}\toprule
原生波长（nm） & 可评时点 & 无方向 & 加真实方向 & 改善（95\% 区间） \\
\midrule
@WAVE_ROWS@
\bottomrule\end{tabular}
\end{center}
\captionp{误差为相对 OD。改善值为前者误差减后者误差，以万分之一 OD 报告。区间来自 9 人 4,000 次配对自助重采样。}
\src{\texttt{summary\_public.json} 及独立复算。\href{https://doi.org/10.1038/s41597-024-04227-7}{来源论文} · \href{https://github.com/Chenguang918/visuomotor/blob/dd564e39cbd9be7a5a707d7bee317309f3c69318/INF/MNI_NIR.xlsx}{作者原始光路几何}。}
\newpage
\sect{逐试次脑电替换 · 固定相同光学时点}{正确试次的早期脑电未优于同人错配}
将首次显示后 80–170 毫秒的后部脑电以对侧减同侧汇总，扣除仅用训练者估计的目标身份、刺激间隔、区组与进度均值。用这个剩余幅度调节有方向的光学时延箱。对照保持当前任务、光学输出、已知事件时标和读出系数，换成同一人、同一目标、同一区组的脑电。供体和当前目标的 0–16 秒响应区间互不重叠。独立复算确认 5,366 个供体匹配均符合条件，最小间隔 16.00 秒，中位 26.85 秒。在光学留出部分提供 2,046 个供体事件。
\begin{center}\includegraphics[width=\linewidth]{figures/eeg_controls.png}\end{center}\vspace{-2mm}
\captionp{图 2\quad 点为基准的绝对误差减去同试次脑电模型的误差。正值表示同试次脑电误差更低，两幅横轴使用不同尺度。区间按 9 名人配对重采样。低、高波长分别使用 96,613、96,723 个匹配时点。}
低波长相对已知方向模型的改善点估计为 @EEG_LO@ 千分之一 OD。高波长为 @EEG_HI@ 千分之一 OD。两者区间均跨零。双波长合计，固定模型使用正确脑电比错试次多 @SWAP_ERROR@ 十万分之一 OD 的误差（$@SWAP_CI@$），仅 1/9 人受益。给错配相同训练机会后，点估计仍偏向错配，区间跨零。后部脑电与中央对照的差值接近零。
\labelp{连续片段与能解释的证据}
\begin{center}\small
\begin{tabular}{lrrrrrr}\toprule
 & \multicolumn{3}{c}{低波长绝对误差} & \multicolumn{3}{c}{高波长绝对误差} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
匿名片段 & 无方向 & 加方向 & 加脑电 & 无方向 & 加方向 & 加脑电 \\
\midrule
@CASES@
\bottomrule\end{tabular}
\end{center}
\captionp{各片段含 400 个连续原生采样。固定例是顺序首段，随机例由种子 2603 决定，困难例为低波长有方向模型误差最大的片段。规则应用于 196 个可用片段。表内为平均绝对 OD 误差。}
显示、名义起手及最终响应的 24 个有方向时延列在扣除共同项后满秩。条件数约 15.4–17.6，源组最大部分相关约 0.76。该任务中的视野、注视与预期手部方向共享空间结构，当前数据仍缺少分解相应来源的独立操纵及短距离光学参考。
\src{主结果 SHA-256 前 16 位为 \texttt{@SHA_MAIN@}，独立复算为 \texttt{@SHA_REPLAY@}。}
\end{document}
"""


def make_tex(study, replay):
    main = study["wavelengths"]
    wave_rows = []
    for position, (name, _, _, _) in enumerate(WAVES):
        wave = main[name]
        m = wave["primary_mae"]["metrics"]
        gain = wave["primary_gain"]["metrics"]["side_vs_unsigned"]
        left, right = study["posterior_native_wavelength_ranges_nm"][position]
        wave_rows.append(typed_row((f"{left:.1f}–{right:.1f}", f"{wave['primary_mae']['samples']:,}",
                                   f"{m['unsigned']['mean_od']:.5f}", f"{m['signed']['mean_od']:.5f}",
                                   rf"${gain['mean_od']*10000:+.2f}\;{interval(gain, 10000)}$")))
    examples = replay["anonymous_segment_sizes_and_errors"]
    cases = []
    for case, label in (("fixed", "固定"), ("random", "随机"), ("hard", "困难")):
        error = examples[case]["per_wavelength_mae_od"]
        cases.append(typed_row((label, *(f"{error[arm][wave]:.4f}" for wave in (0, 1)
                                          for arm in ("unsigned", "signed", "posterior")))))
    def measure(wave, arm):
        return main[wave]["primary_mae"]["metrics"][arm]["mean_od"]

    def change(wave):
        return 1e3 * main[wave]["erp_gain"]["metrics"]["posterior_vs_signed"]["mean_od"]

    def response(wave):
        return 1e3 * main[wave]["source_fit"]["signed"]["signed_display_4_to_8_s_mean_od"]

    summary = study["combined_wavelength_standardized_erp"]["metrics"]["posterior_vs_frozen_swap"]
    lower, upper = [-1e5 * value for value in summary["ci95_od"][::-1]]
    fields = dict(NHELD=study["coverage"]["assessment"]["qualified_people"], BHELD=study["coverage"]["assessment"]["qualified_blocks"],
                  BASE_LO=f"{measure('low','unsigned'):.5f}", SIDE_LO=f"{measure('low','signed'):.5f}",
                  BASE_HI=f"{measure('high','unsigned'):.6f}", SIDE_HI=f"{measure('high','signed'):.6f}",
                  AMP_LO=f"{response('low'):+.2f}", AMP_HI=f"{response('high'):+.2f}",
                  EEG_LO=f"{change('low'):+.2f}", EEG_HI=f"{change('high'):+.2f}",
                  SWAP_ERROR=f"{-1e5*summary['mean_od']:.2f}", SWAP_CI=rf"[{lower:.2f},\,{upper:.2f}]",
                  JOINT_P=f"{replay['joint_wavelength_permutation_upper_tail_p']:.3f}", WAVE_ROWS="\n".join(wave_rows),
                  CASES="\n".join(cases), SHA_MAIN=EVIDENCE["summary_public.json"][:16],
                  SHA_REPLAY=EVIDENCE["independent_verification_public.json"][:16])
    return re.sub(r"@([A-Z0-9_]+)@", lambda match: str(fields[match[1]]), TEMPLATE)


def verify(out):
    pdf = out / "report.pdf"
    pages = []
    with fitz.open(pdf) as doc:
        if len(doc) != 2:
            raise ValueError("expected two report pages")
        for page in doc:
            words = page.get_text("words")
            bounds = fitz.Rect(min(w[0] for w in words), min(w[1] for w in words),
                               max(w[2] for w in words), max(w[3] for w in words))
            cjk = sum("\u4e00" <= c <= "\u9fff" for c in page.get_text())
            if cjk < 300 or not fitz.Rect(42, 35, 555, 831).contains(bounds):
                raise ValueError(f"missing or clipped report text: {bounds}")
            images = page.get_images()
            if len(images) != 1:
                raise ValueError("expected a single embedded RGB bitmap per page")
            rect = page.get_image_rects(images[0][0])[0]
            ppi = round(images[0][2] * 72 / rect.width)
            if not 200 <= ppi <= 300 or not fitz.Rect(45, 43, 555, 780).contains(rect):
                raise ValueError("image resolution or position lies outside the PDF contract")
            pages.append(dict(page=page.number+1, text_bounds=list(bounds), searchable_chinese=cjk, bitmap_ppi=ppi))
        body = "".join(page.get_text() for page in doc)
        if any(term not in body for term in ("0.18484", "0.625", "5,366", "96,613", "3.18")):
            raise ValueError("a required measured result is not extractable as text")
    images = subprocess.check_output(["pdfimages", "-list", str(pdf)], text=True).splitlines()[2:]
    if len(images) != 2:
        raise ValueError("PDF bitmap table did not match the two PNGs")
    return dict(status="passed", pdf_sha256=file_sha256(pdf), pages=pages, pdfimages_rows=images)


def build(out):
    if (out / "verification.json").exists():
        raise FileExistsError("retain the verified optical report and use a fresh export")
    for name, digest in EVIDENCE.items():
        if file_sha256(RUN / name) != digest:
            raise ValueError(f"versioned evidence changed: {name}")
    study, replay = (json.loads((RUN / name).read_text()) for name in EVIDENCE)
    if replay["summary_sha256"] != EVIDENCE["summary_public.json"]:
        raise ValueError("independent evidence was not bound to this measured fit")
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    make_figure(figures, study)
    tex = out / "report.tex"
    tex.write_text(make_tex(study, replay), encoding="utf-8")
    with TemporaryDirectory() as scratch:
        subprocess.run(["xelatex", "-halt-on-error", "-interaction=nonstopmode", "-output-directory", scratch, tex.name],
                       cwd=out, check=True)
        (out / "report.pdf").write_bytes((Path(scratch) / "report.pdf").read_bytes())
    check = verify(out)
    check.update(retained_evidence_sha256=EVIDENCE, renderer_sha256=file_sha256(__file__), tex_sha256=file_sha256(tex),
                 bitmap_sha256={p.name: file_sha256(p) for p in figures.glob("*.png")})
    (out / "verification.json").write_text(json.dumps(check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out / "report.pdf"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    print(build(parser.parse_args().output.resolve()))
