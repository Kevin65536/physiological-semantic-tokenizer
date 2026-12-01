"""Draw retained one-byte comparisons and measurable state descriptors."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import fit_open_visuomotor_latency as parent
import fit_open_visuomotor_state_packet as study
from fetch_open_cmx import atomic_json
from verify_open_visuomotor_state_packet import checked_decode


def render():
    cfg = yaml.safe_load(study.CONFIG.with_name("open_visuomotor_state_packet_v1_2.yaml").read_text())
    out = parent.ROOT / cfg["output"]
    summary = json.loads((out / "summary_public.json").read_text())
    verify = json.loads((out / "verification_public.json").read_text())
    if verify["status"] != "passed" or summary["status"] != "completed":
        raise ValueError("plotting requires verified public states and predictions")
    by = pd.read_csv(out / "people_local.csv")
    colors = dict(vector="#007368", product="#876245", all_eeg="#635d8c", all_optical="#457da0")
    labels = dict(
        vector="4 + 4 vector", product="4 + 4 PCA product", all_eeg="8 EEG bits", all_optical="8 optical bits"
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), layout="constrained", sharey=True)
    for ax, (endpoint, title) in zip(
        axes,
        [
            ("physical_nmse", "Equal sensor weight"),
            ("mu_asymmetry_nmse", "Motor mu contrast"),
            ("optical_slopes_nmse", "4 optical slopes"),
        ],
    ):
        part = by[by.endpoint.eq(endpoint)].pivot(index="subject", columns="arm", values="value")
        for j, arm in enumerate(colors):
            y = len(colors) - j - 1
            ax.scatter(part[arm], y + np.linspace(-0.10, 0.10, len(part)), s=10, alpha=0.52, color=colors[arm])
            ax.plot(part[arm].mean(), y, "D", color=colors[arm], ms=5)
        ax.set(
            title=title,
            xlabel="Squared error / source variance",
            yticks=np.arange(4)[::-1],
            yticklabels=labels.values(),
        )
        ax.grid(axis="x", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    lo = 0.0
    hi = max(a.get_xlim()[1] for a in axes)
    for ax in axes:
        ax.set_xlim(lo, hi)
    fig.savefig(out / "physical_retention_public.png", dpi=240)
    plt.close(fig)

    src_cfg = study.CONFIG.with_name(cfg["parent"])
    root = parent.ROOT / yaml.safe_load(src_cfg.read_text())["output"]
    meta, fields, avail, features, _ = parent.read_prepared(root, contract_sha=parent.file_sha256(src_cfg))
    idx = np.flatnonzero(avail[0] & avail[1])
    offered = meta.iloc[idx].reset_index(drop=True)
    held = np.flatnonzero(offered.split.eq("assessment"))
    with np.load(out / "reference_book_public.npz", allow_pickle=False) as book, np.load(
        out / f"packets_{study.SEEDS[0]}_local.npz", allow_pickle=False
    ) as packet:
        truth = []
        estimated = []
        for j, (sensor, cols) in enumerate([("eeg", study.SCALP), ("optical", study.OPTICAL)]):
            key = "vector_" + sensor + "_"
            take = [features[sensor + "_names"].index(k) for k in cols]
            truth.append(((fields[j + 1][idx] - book[key + "mean"]) / book[key + "scale"])[held][:, take])
            pred = checked_decode(packet["vector"], j, book, "vector")
            estimated.append(((pred - book[key + "mean"]) / book[key + "scale"])[held][:, take])
    observed = np.column_stack(truth)
    decoded = np.column_stack(estimated)
    loss = 0.5 * np.square(observed[:, 0] - decoded[:, 0]) + 0.5 * np.square(
        observed[:, 1:] - decoded[:, 1:]
    ).mean(1)
    choices = [0, int(np.random.default_rng(2401).integers(len(held))), int(loss.argmax())]
    names = ["First eligible", "Seeded sample", "Largest 5-attribute error"]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), layout="constrained", sharey=True)
    for ax, loc, title in zip(axes, choices, names):
        y = np.arange(5)[::-1]
        ax.hlines(y, observed[loc], decoded[loc], color="#adb8bb")
        ax.plot(observed[loc], y, "o", color="#283841", ms=5, label="Measured")
        ax.plot(decoded[loc], y, "D", color="#007368", ms=4.5, label="Decoded")
        ax.axvline(0, ls=":", lw=0.7, color="0.45")
        ax.set(
            title=title,
            xlabel="Source standard deviations",
            yticks=y,
            yticklabels=[
                "Motor mu L−R",
                "Anterior, low",
                "Anterior, high",
                "Posterior, low",
                "Posterior, high",
            ],
        )
        ax.spines[["top", "right"]].set_visible(False)
    limit = max(abs(np.r_[observed[choices].ravel(), decoded[choices].ravel()])) * 1.12
    for ax in axes:
        ax.set_xlim(-limit, limit)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=2)
    fig.savefig(out / "descriptor_cases_public.png", dpi=240)
    plt.close(fig)
    atomic_json(
        out / "figure_cases_local.json",
        dict(
            cases=[
                dict(rule=name, trial_row=int(idx[held[loc]]), physical_nmse=float(loss[loc]))
                for name, loc in zip(names, choices)
            ],
            measured=observed[choices].tolist(),
            decoded=decoded[choices].tolist(),
        ),
    )
    # A descriptive source-center vs held mean comparison for each of the 16 physical words.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for ax, (port, field, title) in zip(
        axes,
        [("eeg", study.SCALP[0], "Motor mu L−R"), ("optical", study.OPTICAL[0], "Anterior low-wave slope")],
    ):
        column = features[port + "_names"].index(field)
        data = [k for k in summary["occupancy"] if k["port"] == port and k["assessment_trials"] > 0]
        z = np.array(
            [(r["standardized_source_centroid"][column], r["measured_assessment_mean"][column]) for r in data]
        )
        extent = max(1.0, abs(z).max() * 1.1)
        ax.plot([-extent, extent], [-extent, extent], ls=":", lw=1, color="0.4")
        ax.scatter(z[:, 0], z[:, 1], s=25, color="#235f74")
        ax.set(
            xlim=(-extent, extent),
            ylim=(-extent, extent),
            title=title,
            xlabel="Installed source centroid (SD)",
            aspect="equal",
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Held measured within-word mean (SD)")
    fig.savefig(out / "installed_states_public.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    render()
