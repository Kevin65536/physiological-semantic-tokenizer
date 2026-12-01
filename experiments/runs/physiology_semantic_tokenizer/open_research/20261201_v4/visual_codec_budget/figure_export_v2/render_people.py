"""Re-export the Visual paired center-shape contrasts from retained person scores."""
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

output = Path(__file__).resolve().parent
people = pd.read_csv(output.parent/"people.csv")
fig, axes = plt.subplots(2, 2, sharex=True, figsize=(10.3, 6.5), layout=None)
source_labels = {"mental_arithmetic": "Mental arithmetic", "wg": "Word generation"}
for ax, (source, color) in zip(axes.ravel(), product(source_labels, ("HbO","HbR")), strict=True):
    frame = people.loc[people.source.eq(source) & people.color.eq(color)]
    scores = frame.pivot(index=["calibration","subject"], columns="arm", values="centered_nmse")
    for person in frame.subject.unique():
        part = scores.xs(person, level="subject")
        line, = ax.plot(part.index, part.permuted_budget-part.ordered_budget, marker="o", label=person)
        ax.plot(part.index, part.local-part.ordered_budget, linestyle="--", lw=1.1, color=line.get_color())
    ax.axhline(0, color=".3", lw=.8)
    ax.set(title=f"{source_labels[source]} · {color}", xticks=[0,.5,1])
    ax.grid(alpha=.16)
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(.5,.005), frameon=False)
fig.supylabel("Reference minus ordered centered NMSE")
fig.supxlabel("Shared gain (0) to per-color gain (1)", y=.055)
fig.suptitle("Equal rate and 640 fitted coefficients\nSolid reference: permuted · Dashed reference: local · Separate vertical scales")
fig.subplots_adjust(left=.11, right=.965, bottom=.16, top=.84, wspace=.22, hspace=.26)
fig.savefig(output/"people.png", dpi=210)
