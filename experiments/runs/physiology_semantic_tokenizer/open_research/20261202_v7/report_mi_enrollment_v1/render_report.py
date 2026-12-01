"""Render the local, de-identified Shin report from verified retained predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from playwright.sync_api import sync_playwright

from verify_report import OUT, RUN, sample_delta, verify

DPI = 240
WIDTH = 174 / 25.4
FONT = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size=9)
BLUE = "#245574"
ORANGE = "#b75427"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#203748", "axes.edgecolor": "#9eacb4",
                     "axes.unicode_minus": False, "xtick.color": "#203748",
                     "ytick.color": "#203748"})


def draw_participants(person, session):
    fig, ax = plt.subplots(figsize=(WIDTH, 1.66))
    fig.subplots_adjust(left=.15, right=.96, bottom=.28, top=.93)
    ax.axvline(0, c="#687780", lw=1, ls="--")
    rows = [(person, "02＋04"), *[(session[session.record == name], name[-2:])
                                     for name in ("session_02", "session_04")]]
    for level, (frame, _) in enumerate(rows[::-1]):
        wide = frame.pivot(index="subject", columns="method", values="log_loss")
        difference = (wide.best_enrolled_unimodal - wide.fusion).to_numpy()
        value, limits = sample_delta(difference)
        jitter = np.linspace(-.095, .095, len(difference))
        ax.scatter(np.sort(difference), level + .12 + jitter, c=BLUE, alpha=.46, s=14,
                   edgecolors="none", zorder=2)
        ax.errorbar(value, level - .13, xerr=[[value - limits[0]], [limits[1] - value]],
                    color=ORANGE, fmt="D", markersize=4, lw=1.7, capsize=3, zorder=3)
    ax.set_yticks(range(len(rows)), [name for _, name in rows[::-1]], fontproperties=FONT)
    ax.set_ylim(-.38, 2.44)
    ax.set_xlim(-.096, .102)
    ax.set_xticks([-.08, -.04, 0., .04, .08])
    ax.set_xlabel("内层选定单端损失 − 融合损失", fontproperties=FONT, labelpad=4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    fig.savefig(OUT / "participant_effects.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def draw_case():
    cases = pd.read_csv(RUN / "cases_local.csv")
    challenge = cases[cases.case.eq("largest_unimodal_log_loss")].set_index("method")
    options = {"best_enrolled_unimodal": "内层选定单端", "fusion": "真六标签融合",
               "fusion_unadapted": "不校准融合", "eog_cue": "眼电＋提示脑电", "schedule": "日程"}
    challenge = challenge.reindex(options)
    p_true = challenge.probability_left.where(challenge.first_left, 1 - challenge.probability_left)
    fig, ax = plt.subplots(figsize=(WIDTH, 1.68))
    fig.subplots_adjust(left=.22, right=.94, bottom=.20, top=.95)
    for idx, value in enumerate(p_true):
        coord = len(p_true) - idx - 1
        ax.plot([0, value], [coord, coord], lw=3, color=BLUE, alpha=.38,
                solid_capstyle="round")
        ax.plot(value, coord, "o", ms=4.5, color=ORANGE if value < .5 else BLUE)
        ax.text(value + .012, coord, f"{value:.3f}", va="center", color="#172c3b", fontsize=9)
    ax.axvline(.5, c="#687780", lw=1, ls="--")
    ax.set_xlim(0, .70)
    ax.set_ylim(-.44, 4.45)
    ax.set_xticks([0, .1, .2, .3, .4, .5, .6, .7])
    ax.set_yticks(range(len(options)), list(options.values())[::-1], fontproperties=FONT)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "difficult_order.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def main():
    _, person, session = verify()
    draw_participants(person, session)
    draw_case()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--allow-file-access-from-files"])
        page = browser.new_page()
        page.goto((OUT / "report.html").as_uri(), wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.pdf(path=OUT / "shin_六标签入组方向顺序解码.pdf",
                 print_background=True, prefer_css_page_size=True)
        browser.close()


if __name__ == "__main__":
    main()
