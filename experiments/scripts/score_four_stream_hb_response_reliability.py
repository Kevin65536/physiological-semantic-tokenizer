"""Measure and replay shared dual-color Hb task profiles on observed training people."""

import argparse
from hashlib import sha256
from pathlib import Path
import resource
import time
import zipfile

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

import score_four_stream_session_response as previous
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, save_npz_atomic, write_json


fixed = previous.fixed
CONFIG = fixed.BASE_CONFIG.with_name("four_stream_hb_response_reliability_v1.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = fixed.ROOT / CFG["output"]
SUPPORT = CFG["support"]
ANALYSIS = CFG["analysis"]
SCORE = np.arange(*SUPPORT["score_slots"])
TIMES = -4 + 2 * np.arange(15)
METHODS = (
    "raw_shared", "zero", "condition_sign_null", "minus_6_seconds", "plus_6_seconds",
    "central_shared", "hard_shared", "raw_same_record", "raw_wrong_record", "raw_wrong_person",
)
CHECKS = {
    "condition_over_zero": ("zero", "raw_shared"),
    "condition_over_sign_null": ("condition_sign_null", "raw_shared"),
    "phase_over_earlier": ("minus_6_seconds", "raw_shared"),
    "phase_over_later": ("plus_6_seconds", "raw_shared"),
    "frontal_over_central": ("central_shared", "raw_shared"),
    "hard_representation_gap": ("hard_shared", "raw_shared"),
    "record_over_common": ("raw_shared", "raw_same_record"),
    "record_over_wrong_session": ("raw_wrong_record", "raw_same_record"),
    "record_over_wrong_person": ("raw_wrong_person", "raw_same_record"),
}


def validate():
    previous.validate()
    if (
        CFG["scope"] != previous.CFG["scope"]
        or fixed.ROOT / CFG["paired_support"] != previous.CONFIG
        or (SUPPORT["dataset"], SUPPORT["task"]) != ("eeg_fnirs_single_trial", "mental_arithmetic")
        or SUPPORT["frontal"] + SUPPORT["central"] != fixed.expanded.CFG["sites"][SUPPORT["task"]][1]
        or SUPPORT["parent_seed"] != fixed.CFG["parent_seed"]
        or SUPPORT["window"] != dict(start_seconds=-5, seconds_per_slot=2, slots=15, rate_hz=10)
        or SUPPORT["baseline_slots"] != [0, 2]
        or SUPPORT["colors"] != ["HbO", "HbR"]
        or ANALYSIS["phase_offsets_slots"] != [-3, 3]
        or SCORE.tolist() != list(range(4, 10))
    ):
        raise ValueError("Hb response scope, parent or native coordinates changed")


def train_prefix(archive, entry, total, count, tail, dtype_kind):
    """Read only the contiguous training rows of a retained public NumPy member."""
    with archive.open(entry + ".npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("unverified retained array format")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != (total, *tail) or fortran or dtype.kind != dtype_kind or not 0 < count < total:
            raise ValueError("unverified retained training prefix coordinate")
        size = count * int(np.prod(tail, dtype=int)) * dtype.itemsize
        payload = stream.read(size)
        if len(payload) != size:
            raise ValueError("missing retained training array rows")
    return np.frombuffer(payload, dtype=dtype).reshape(count, *tail)


@torch.inference_mode()
def decode_hb(ids, scales):
    net = fixed.load_parent(SUPPORT["parent_seed"]).nets[1]
    parts = []
    batch = CFG["resources"]["decoder_batch"]
    for start in range(0, len(ids), batch):
        sample = ids[start:start + batch]
        seq = {name: torch.from_numpy(sample[:, i].astype(np.int64)).flatten(0, 1)
               for i, name in enumerate("SO")}
        leaves = net.decode_ids(seq)
        leaves = torch.stack([leaves[name] for name in "SO"], dim=1).reshape(len(sample), 4, 2, 15, 40)
        values = leaves.numpy() * scales[start:start + batch, :, None, None, None]
        parts.append(values)
    return np.concatenate(parts)


def hb_slots(waves):
    """Return baseline-referenced site × color × slot arrays from interleaved Hb."""
    values = waves.reshape(*waves.shape[:-1], 20, 2).mean(-2, dtype=np.float64).swapaxes(-1, -2)
    return previous.baseline_response(values)


def measure():
    ledger = fixed.ledger()
    train = ledger.loc[ledger.split.eq("train")]
    if (not train.index.equals(pd.RangeIndex(len(train))) or
            set(train.loc[train.task.eq(SUPPORT["task"]), "dataset"]) != {SUPPORT["dataset"]}):
        raise ValueError("unverified public training order")
    records, coverage = previous.pair_records(train)
    meta = pd.DataFrame(
        (dict(subject=person, record=record, half=half, pairs=len(blocks))
         for (person, record), halves in records.items() for half, blocks in enumerate(halves))
    )
    pair_ids = [list(block.id) for halves in records.values() for blocks in halves for block in blocks]
    selected = pd.Index(train.id).get_indexer(np.ravel(pair_ids))
    if (selected < 0).any() or len(np.unique(selected)) != len(selected):
        raise ValueError("complete halves require disjoint training event IDs")

    panel_data = fixed.PANEL_DIR / "train.npz"
    panel = fixed.base.read(fixed.PANEL_DIR / "panel.json")
    model = fixed.parent_dir(SUPPORT["parent_seed"])
    expected = dict(
        schema="fixed_expanded_four_site_v1", parent_seed=SUPPORT["parent_seed"],
        checkpoint_sha256=file_sha256(model / "weights.pt"),
        ledger_sha256=file_sha256(fixed.PARENT / "events.csv"),
        cache_verification_sha256=file_sha256(fixed.native.CACHE / "verification.json"),
    )
    if panel["status"] != "completed" or any(panel["identity"].get(k) != v for k, v in expected.items()):
        raise ValueError("retained training measurements changed identity")
    gain = panel["gains"][SUPPORT["task"]]
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Hb train scale requires a positive frozen gain")
    with np.load(panel_data, allow_pickle=False) as source:
        np.testing.assert_array_equal(source["events"], train.id)
        native_scale = source["scale"][selected, 1] / gain
        raw = source["hb"][selected] * native_scale[..., None, None]
    if raw.shape != (len(selected), 4, 15, 40) or native_scale.shape != (len(selected), 4):
        raise ValueError("retained native Hb coordinate changed")

    tokens = model / "tokens.npz"
    with zipfile.ZipFile(tokens) as source:
        prefix_event = train_prefix(source, "events", len(ledger), len(train), (), "U")
        prefix_ids = train_prefix(source, "ids", len(ledger), len(train), (4, 4, 15), "u")
    np.testing.assert_array_equal(prefix_event, train.id)
    if prefix_ids.dtype != np.uint16:
        raise ValueError("retained representation must use the registered hard integer storage")
    ids = prefix_ids[selected, 2:]
    leaves = decode_hb(ids, native_scale)
    measured, decoded = hb_slots(raw), hb_slots(leaves.sum(2))
    if (not all(np.isfinite(array).all() for array in (measured, decoded, leaves, native_scale))
            or not np.all(native_scale > 0)):
        raise ValueError("nonfinite physically paired data")
    blocks = pd.DataFrame(pair_ids, columns=["ma_event", "bl_event"])
    blocks["half_row"] = np.repeat(meta.index, meta.pairs)
    paired = np.stack((measured, decoded)).reshape(2, len(blocks), 2, 4, 2, 15)
    differences = paired[:, :, 0] - paired[:, :, 1]
    source = dict(panel=panel["identity"], train_waveform_sha256=file_sha256(panel_data),
                  integer_train_sha256=sha256(prefix_ids.tobytes()).hexdigest())
    return meta, blocks, coverage, differences, leaves, ids, source


def group_halves(meta, blocks, values):
    return np.stack([values[..., blocks.half_row.eq(i).to_numpy(), :, :, :].mean(-4)
                     for i in meta.index], axis=-4)


def templates(values, people, fit, person_order):
    return np.stack([values[..., fit & (people == person), :, :, :].mean(-4)
                     for person in person_order], axis=-4)


def estimate(meta, blocks, differences):
    rng = np.random.default_rng(ANALYSIS["case_seed"])
    contrast = group_halves(meta, blocks, differences)
    signs = rng.choice([-1, 1], size=(ANALYSIS["condition_draws"], len(blocks), 1, 1, 1))
    null = group_halves(meta, blocks, differences[0] * signs)
    raw, hard = contrast
    y = raw[:, :2][..., SCORE]
    scale = np.empty((len(meta), 2, 2, 1))
    estimates = np.empty((len(meta), len(METHODS), *y.shape[1:]))
    errors = np.empty_like(estimates)
    draws = np.empty((len(meta), ANALYSIS["condition_draws"]))
    grid = ANALYSIS["source_people_grid"]
    learning = []
    people, half, record = (meta[name].to_numpy() for name in ("subject", "half", "record"))
    for person in np.unique(people):
        fit_people = np.unique(people[people != person])
        if len(fit_people) < max(grid):
            raise ValueError("source-person curve requires the predeclared fitting support")
        for direction in (0, 1):
            fit = (people != person) & (half != direction)
            hold = (people == person) & (half == direction)
            scale[hold, ..., 0] = raw[fit, :2][..., SCORE].std((0, 3))
            if not np.all(scale[hold] > 0):
                raise ValueError("fitting profiles require positive measured variability per color and site")
            profiles = templates(contrast, people, fit, fit_people)
            raw_profile, hard_profile = profiles.mean(1)
            null_profile = templates(null, people, fit, fit_people).mean(1)[:, :2][..., SCORE]
            for i in np.flatnonzero(hold):
                same = np.flatnonzero((people == person) & (half != direction) & (record == record[i]))
                wrong = np.flatnonzero((people == person) & (half != direction) & (record != record[i]))
                donors = np.flatnonzero(fit & (record == record[i]))
                if len(same) != 1 or not len(donors) or not len(wrong):
                    raise ValueError("incomplete matched record-control support")
                variants = (
                    raw_profile[None, :2][..., SCORE],
                    np.zeros_like(y[i:i + 1]), null_profile,
                    raw_profile[None, :2][..., SCORE - 3], raw_profile[None, :2][..., SCORE + 3],
                    raw_profile[None, 2:][..., SCORE], hard_profile[None, :2][..., SCORE],
                    raw[same, :2][..., SCORE], raw[wrong, :2][..., SCORE], raw[donors, :2][..., SCORE],
                )
                for j, predictions in enumerate(variants):
                    estimates[i, j] = predictions.mean(0)
                    squared = np.square((predictions - y[i]) / scale[i])
                    errors[i, j] = squared.mean(0)
                    if METHODS[j] == "condition_sign_null":
                        draws[i] = squared.mean((1, 2, 3))
            for k in [*grid, len(fit_people)]:
                reps = 1 if k == len(fit_people) else ANALYSIS["source_people_draws"]
                permutation = [rng.choice(len(fit_people), size=k, replace=False) for _ in range(reps)]
                prediction = profiles[0, permutation][:, :, :2][..., SCORE].mean(1)
                loss = np.square((prediction[:, None] - y[hold]) / scale[hold][None]).mean()
                learning.append(dict(subject=person, half=direction, source_people=k, raw_shared_nmse=float(loss)))
    return contrast, y, scale, estimates, errors, draws, pd.DataFrame(learning)


def statistics(meta, errors):
    rows = []
    for method, error in zip(METHODS, errors.transpose(1, 0, 2, 3, 4), strict=True):
        for color, score in (("Both", error), ("HbO", error[:, :, :1]), ("HbR", error[:, :, 1:])):
            frame = meta[["subject", "record", "half"]].assign(nmse=score.mean((1, 2, 3)))
            rows.append(frame.assign(method=method, chromophore=color))
    record_scores = pd.concat(rows, ignore_index=True)
    people = record_scores.groupby(["subject", "method", "chromophore"], as_index=False).nmse.mean()
    wide = people.pivot(index=["subject", "chromophore"], columns="method", values="nmse")
    contrasts = pd.DataFrame({name: wide[control] - wide[candidate]
                              for name, (control, candidate) in CHECKS.items()}).reset_index()
    rng = np.random.default_rng(ANALYSIS["case_seed"])
    totals = []
    for color, group in contrasts.groupby("chromophore"):
        indices = rng.integers(len(group), size=(ANALYSIS["bootstrap_draws"], len(group)))
        for name in CHECKS:
            values = group[name].to_numpy()
            ci = np.quantile(values[indices].mean(1), [.025, .975])
            totals.append(dict(chromophore=color, contrast=name, people=len(values), mean=float(values.mean()),
                               positive_people=int(np.sum(values > 0)), ci_low=float(ci[0]), ci_high=float(ci[1]),
                               passes=bool(values.mean() >= ANALYSIS["minimum_nmse_reduction"] and
                                           np.mean(values > 0) >= ANALYSIS["positive_people_fraction"])))
    return record_scores, people, contrasts, pd.DataFrame(totals)


def verdict(scores):
    passed = scores.loc[scores.chromophore.eq("Both")].set_index("contrast").passes
    common = bool(passed.condition_over_zero and passed.condition_over_sign_null)
    return dict(
        common_task_detectable=common,
        time_specific_common_profile=bool(common and passed.phase_over_earlier and passed.phase_over_later),
        frontal_over_central=bool(common and passed.frontal_over_central),
        direct_hard_repair_admitted=bool(common and passed.hard_representation_gap),
        record_matching_supported=bool(
            passed.record_over_common and passed.record_over_wrong_session and passed.record_over_wrong_person),
    )


def shape_scores(meta, profiles, scale):
    raw, hard = profiles[:, :, :2][..., SCORE]
    changed = (hard - raw) / scale
    centered_hard = hard - hard.mean(-1, keepdims=True)
    centered_raw = raw - raw.mean(-1, keepdims=True)
    centered = (centered_hard - centered_raw) / scale
    denom = np.linalg.norm(centered_hard, axis=-1) * np.linalg.norm(centered_raw, axis=-1)
    correlation = np.divide(
        (centered_hard * centered_raw).sum(-1), denom, where=denom > 0,
        out=np.full(denom.shape, np.nan),
    )
    scores = []
    for axis, color in enumerate(SUPPORT["colors"]):
        scores.append(meta.assign(
            chromophore=color, direct_nmse=np.square(changed[:, :, axis]).mean((1, 2)),
            centered_nmse=np.square(centered[:, :, axis]).mean((1, 2)),
            mean_bias_native=(hard - raw)[:, :, axis].mean((1, 2)),
            rmse_native=np.sqrt(np.square(hard - raw)[:, :, axis].mean((1, 2))),
            site_shape_r=np.nanmean(correlation[:, :, axis], axis=1),
        ))
    mapping = pd.concat(scores, ignore_index=True)
    return mapping, mapping.drop(columns=["record", "half", "pairs"]).groupby(
        ["subject", "chromophore"], as_index=False).mean(numeric_only=True)


def synthetic():
    rng = np.random.default_rng(12011)
    meta = pd.DataFrame(
        [(person, record, half) for person in range(10) for record in previous.RECORDS for half in (0, 1)],
        columns=["subject", "record", "half"],
    )
    blocks = pd.DataFrame({"half_row": np.repeat(meta.index, 3)})
    null = rng.normal(0, 0.4, (2, len(blocks), 4, 2, 15))
    planted = null.copy()
    planted[0, :, :2] += np.exp(-.5 * ((TIMES - 9) / 2) ** 2) * np.array([2.0, -1.6])[:, None]
    findings = {}
    for name, difference in (("independent", null), ("planted", planted)):
        _, _, _, _, errors, _, _ = estimate(meta, blocks, difference)
        findings[name] = verdict(statistics(meta, errors)[-1])
    if any(findings["independent"].values()) or not all(
        findings["planted"][field] for field in
        ("common_task_detectable", "time_specific_common_profile", "frontal_over_central",
         "direct_hard_repair_admitted")
    ) or findings["planted"]["record_matching_supported"]:
        raise ValueError("independent and planted Hb profile checks failed")
    return findings


def draw_figures(meta, targets, predictions, errors, people, learning):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rng = np.random.default_rng(ANALYSIS["case_seed"])
    fixed, random = 0, int(rng.integers(1, len(meta)))
    worst = int(np.argmax(np.where(np.isin(meta.index, [fixed, random]), -np.inf,
                                  errors[:, METHODS.index("raw_shared")].mean((1, 2, 3)))))
    cases = meta.iloc[[fixed, random, worst]].assign(selection=["Fixed", "Random", "Difficult"])
    fig, axes = plt.subplots(3, 2, figsize=(9.2, 8), sharex=True, sharey="col", layout="constrained")
    for row, (idx, chosen) in enumerate(cases.iterrows()):
        for color, ax in enumerate(axes[row]):
            ax.axhline(0, color=".7", linewidth=.8)
            ax.plot(TIMES[SCORE], targets[idx, :, color].mean(0), "k.-", label="Observed frontal")
            for name, style, label in (("raw_shared", "s--", "Raw shared"),
                                        ("hard_shared", "^:", "Hard decoded shared"),
                                        ("raw_same_record", "x-.", "Own opposite half")):
                ax.plot(TIMES[SCORE], predictions[idx, METHODS.index(name), :, color].mean(0), style, label=label)
            ax.set_title(f"{chosen.selection} · {chosen.subject} · {chosen.record} · {'early' if chosen.half == 0 else 'late'}")
            ax.set_ylabel(f"{SUPPORT['colors'][color]}, relative Hb")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from event marker")
    axes[0, 1].legend(fontsize=8)
    fig.suptitle("MA minus BL, mean of two frontal Hb pairs")
    fig.savefig(OUT / "shared_hb_cases.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.25), layout="constrained")
    scores = learning.groupby(["subject", "source_people"], as_index=False).raw_shared_nmse.mean()
    for _, rows in scores.groupby("subject"):
        ax.plot(rows.source_people, rows.raw_shared_nmse, ".-", color=".72", alpha=.65)
    avg = scores.groupby("source_people").raw_shared_nmse.mean()
    zero = people.loc[people.method.eq("zero") & people.chromophore.eq("Both"), "nmse"].mean()
    ax.plot(avg.index, avg, "o-", color="#146987", label="Raw shared, mean person")
    ax.axhline(zero, ls="--", color=".35", label="Zero forecast, mean person")
    ax.set(xlabel="Other participants used to fit the template", ylabel="Held-person frontal Hb NMSE",
           xticks=avg.index)
    ax.legend(fontsize=9)
    fig.savefig(OUT / "source_people_curve.png", dpi=220)
    plt.close(fig)
    return cases


def run():
    validate()
    with owner_lock(OUT), threadpool_limits(limits=CFG["resources"]["numerical_threads"]):
        if (OUT / "summary.json").exists():
            raise FileExistsError("completed Hb response evidence retained")
        torch.set_num_threads(CFG["resources"]["numerical_threads"])
        begin = time.monotonic()
        (OUT / "resolved.yaml").write_text(CONFIG.read_text())
        write_json(OUT / "synthetic.json", synthetic())
        meta, blocks, support, parts, branches, ids, identity = measure()
        profiles, y, scale, predictions, errors, null, learning = estimate(meta, blocks, parts)
        records, people, contrasts, totals = statistics(meta, errors)
        record_shape, person_shape = shape_scores(meta, profiles, scale)
        cases = draw_figures(meta, y, predictions, errors, people, learning)
        for name, data in (
            ("record_halves", meta), ("block_pairs", blocks), ("support", support), ("record_scores", records),
            ("people", people), ("paired_people", contrasts), ("contrasts", totals), ("source_people_curve", learning),
            ("record_shape", record_shape), ("person_shape", person_shape), ("cases", cases.assign(half_row=cases.index)),
        ):
            data.to_csv(OUT / f"{name}.csv", index=False)
        save_npz_atomic(
            OUT / "predictions.npz", methods=np.asarray(METHODS), score_slots=SCORE, measured=y,
            fit_sd=scale, predicted=predictions, score_element_nmse=errors, sign_null_nmse=null,
            raw_and_hard_block_contrasts=parts, raw_and_hard_half_contrasts=profiles,
            native_decoded_hb_branches=branches, hb_hard_ids=ids,
        )
        usage = resource.getrusage(resource.RUSAGE_SELF)
        aggregate = people.loc[people.chromophore.eq("Both")].groupby("method").nmse.mean()
        write_json(OUT / "summary.json", dict(
            status="completed", experiment_id=CFG["experiment_id"], scope=CFG["scope"], lineage=identity,
            people=int(meta.subject.nunique()), records=len(meta) // 2, events=2 * len(blocks),
            methods_nmse=aggregate.to_dict(), decisions=verdict(totals), config_sha256=file_sha256(CONFIG),
            implementation_sha256=file_sha256(Path(__file__)), wall_seconds=time.monotonic() - begin,
            user_cpu_seconds=usage.ru_utime, system_cpu_seconds=usage.ru_stime, peak_rss_mib=usage.ru_maxrss / 1024,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Run software controls without measured sources")
    args = parser.parse_args()
    if args.synthetic:
        validate()
        print(synthetic())
    else:
        run()
