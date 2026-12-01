"""Replay the held CMx utility weights from verified local source receipts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

import train_open_cmx_context as utility
from src.data import cmx7_mm_context as adapter


def audit_waveforms(output, active, arrays, affine, parents, seed, actual, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(cfg["comparisons"]["seed"])
    candidate = active[active.split.eq("validation")]
    people = sorted(candidate.subject.unique())
    baseline = actual[actual.method.eq("raw_fused_ridge") & actual.support.eq("active")].groupby("subject").nll.mean()
    cases = {"fixed": people[0], "random": rng.choice(people[1:])}
    cases["difficult"] = baseline.drop(list(cases.values())).idxmax()
    multiplier, offset = (np.asarray(affine[key]) for key in ("scale", "offset"))
    fits = parents[seed]
    labels = ("MA HbO", "MA HbR", "NB+MA HbO", "NB+MA HbR")
    palette = dict(local=("Local 2 s", "#4477aa", ":"), whole_residual=("Whole 6 s + residual", "#228833", "-"))
    site = 0
    fig, axes = plt.subplots(len(cases), 4, figsize=(15, 6.8), layout="constrained", sharex=True)
    ledger = []
    for (case, subject), subplots in zip(cases.items(), axes, strict=True):
        clip = candidate[candidate.subject.eq(subject)]
        event_offset = clip.offset_s.min()
        for task_i, task in enumerate(utility.TASKS):
            row = clip[clip.task.eq(task) & clip.offset_s.eq(event_offset)].index.item()
            observed = arrays["hb"][row, site]
            calibrated = np.asarray(observed * multiplier + offset, dtype=np.float32)[None]
            for color in (0, 1):
                axis = subplots[2 * task_i + color]
                t = np.arange(60) / 10
                axis.plot(t, observed[:, color], color="#222222", label="Measured")
                for arm, (title, tint, style) in palette.items():
                    ids = fits[arm].encode(calibrated)
                    decoded = (fits[arm].decode(ids)["full"][0] - offset) / multiplier
                    axis.plot(t, decoded[:, color], color=tint, linestyle=style, label=title)
                if case == "fixed":
                    axis.set_title(labels[2 * task_i + color])
                if task_i == color == 0:
                    axis.set_ylabel(f"{case} | {subject}")
                axis.grid(alpha=.14)
            ledger.append(dict(case=case, subject=subject, task=task, offset_from_first_prompt_s=int(event_offset),
                               site=cfg["input"]["hb_sites"][site], seed=seed))
    for axis in axes[-1]:
        axis.set_xlabel("Seconds from clip onset")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle(f"CMx session 03 | {cfg['input']['hb_sites'][site]} | relative Hb, separate vertical scales")
    fig.savefig(output / "codec_waveforms.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(ledger).to_csv(output / "codec_examples.csv", index=False)


def main():
    torch.set_num_threads(1)
    cfg = utility.read_config()
    output = utility.REGISTERED_OUTPUT.with_name("utility_v2_1")
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["status"] != "completed" or summary["identity"]["config_sha256"] != utility.file_sha256(utility.CONFIG):
        raise ValueError("only verify the completed frozen utility scope")
    actual = pd.read_csv(output / "block_predictions.csv")
    with TemporaryDirectory(prefix="cmx-utility-replay-") as scratch:
        utility.OUTPUT = Path(scratch)
        ledger, meta, all_arrays, _ = utility.collect_inputs(cfg, adapter.load_cmx_context_record,
                                                              adapter.paired_context_chronology)
        retained = pd.read_csv(output / "planned_windows.csv")
        pd.testing.assert_frame_equal(ledger, retained, check_dtype=False)

    still = np.flatnonzero(meta.view.eq("active"))
    active = meta.iloc[still].reset_index(drop=True)
    active_arrays = {name: value[still] for name, value in all_arrays.items()}
    block, membership = utility.block_axis(active)
    _, (train, held) = utility.visits(block, cfg["training"]["folds"])
    parents, loc, sd, hashes = utility.frozen.frozen_models(utility.frozen.config())
    if hashes != summary["frozen_hb"]:
        raise ValueError("exact frozen Hb model parents changed")
    maximum_abs_gap = 0.
    checked = 0
    for seed in cfg["training"]["seeds"]:
        design, affine, ids, wave = utility.variant_design(active_arrays, block, membership, train, parents, loc, sd, seed)
        np.testing.assert_equal(affine, summary["fit"]["affine"][str(seed)]["public_fit"])
        with np.load(output / f"codec_{seed}.npz", allow_pickle=False) as saved:
            for codec in ids:
                np.testing.assert_array_equal(ids[codec], saved[f"{codec}_ids"])
                np.testing.assert_allclose(wave[codec], saved[f"{codec}_nmse"], rtol=0, atol=1e-12)
        for arm, optical in utility.NEURAL.items():
            data = design["eeg"], design[optical]
            checkpoint = torch.load(output / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True)
            record = utility.ContextReader(data[0].shape[-1], data[1].shape[-1], cfg["training"]["width"])
            record.load_state_dict(checkpoint["model"])
            record.eval()
            scales = [[v.numpy() for v in item] for item in checkpoint["inputs"]]
            observed = actual[actual.method.eq(arm) & actual.seed.eq(seed)]
            for view, ports in [("active", (True, True)), ("eeg_only", (True, False)), ("hb_only", (False, True))]:
                replayed = utility.deployment(record, data, block, membership, held, scales, ports)
                rows = observed[observed.support.eq(view)]
                np.testing.assert_array_equal(rows[utility.GROUP], block.iloc[held][utility.GROUP])
                max_abs = float(np.abs(replayed - rows.logit.to_numpy()).max())
                maximum_abs_gap = max(maximum_abs_gap, max_abs)
                np.testing.assert_allclose(replayed, rows.logit.to_numpy(), atol=3e-7, rtol=3e-7)
                checked += len(rows)
    result = dict(status="completed", summary_sha256=utility.file_sha256(summary_path),
                  predictions_replayed=checked, maximum_prediction_difference=maximum_abs_gap,
                  all_saved_codec_ids_replayed=True, exact_planned_clip_ledger=True)
    first = cfg["training"]["seeds"][0]
    audit_waveforms(output, active, active_arrays, summary["fit"]["affine"][str(first)]["public_fit"], parents, first, actual, cfg)
    utility.frozen.source.atomic_json(output / "verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
