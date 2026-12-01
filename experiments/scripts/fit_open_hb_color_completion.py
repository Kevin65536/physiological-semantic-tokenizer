"""Fit and score a four-bit completion codec with one exported Hb color visible."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
import score_open_cmx_codec as external
import train_open_hb_shape as source
from src.foundation import hb_color_completion as completion
from src.foundation.hb_binned_shapes import pack4, unpack4
from src.utils.io import file_sha256, save_npz_atomic


ROOT = source.fixed.ROOT
CONFIG = source.CONFIG.with_name("open_hb_color_completion_v1.yaml")
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v7/color_completion_v1"
EXPERIMENT = "TK-OPEN-HB-COLOR-COMPLETION-v1"
CONFIG_SHA256 = "0566a8091071266ea1aff6841a741aedf8a774b86121a2e360767ba911b47c4b"
SEED = 2602
TASK = "mental_arithmetic"
COLORS = ("HbO", "HbR")
SLOT = ["subject", "record", "episode", "site", "clip"]
CMX_FILES = ("assessment_clips.npz", "assessment_support.csv")


@dataclass(frozen=True)
class Panel:
    ledger: pd.DataFrame
    samples: np.ndarray  # scored rows, previous/current, six bins, two colors

    @property
    def scored(self):
        return self.ledger.loc[self.ledger.pair_status.eq("scored")].reset_index(drop=True)


def adjacent_pairs(ledger, waveforms):
    """Require the original immediate predecessor within the same physical stream."""
    ledger = ledger.reset_index(drop=True).copy()
    current = ledger.source_status.eq("scored").to_numpy()
    if ledger.duplicated(SLOT).any() or waveforms.shape != (int(current.sum()), 60, 2):
        raise ValueError("ambiguous optical clip keys or wrong parent waveform shape")
    if not np.isfinite(waveforms).all():
        raise ValueError("parent marked a nonfinite optical clip as scored")
    waveform_rows = np.full(len(ledger), -1)
    waveform_rows[current] = np.arange(len(waveforms))
    lookup = {key: index for index, key in enumerate(ledger[SLOT].itertuples(index=False, name=None))}
    previous = np.array([lookup.get((*key[:-1], key[-1] - 1), -1) for key in lookup], dtype=int)
    prev_valid = (previous >= 0) & current[np.maximum(previous, 0)]
    available = current & prev_valid
    ledger["pair_status"] = np.select(
        [~current, previous < 0, ~prev_valid], ["source_unavailable", "no_adjacent_clip", "adjacent_unavailable"],
        default="scored",
    )
    result_rows = np.flatnonzero(available)
    indices = np.column_stack((waveform_rows[previous[result_rows]], waveform_rows[result_rows]))
    binned = waveforms.reshape(-1, 6, 10, 2).mean(axis=2, dtype=np.float64)
    return Panel(ledger, binned[indices])


def load_contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    if (file_sha256(CONFIG) != CONFIG_SHA256 or cfg["experiment_id"] != EXPERIMENT
            or ROOT / cfg["output"] != OUT):
        raise ValueError("expected the frozen v7 single-color completion contract")
    shape_path = source.OUTPUT / "summary.json"
    shape = json.loads(shape_path.read_text())
    cmx = external.OUTPUT / "summary.json"
    cmx_receipt = json.loads(cmx.read_text())
    if (shape["status"] != "completed" or shape["experiment"] != "TK-OPEN-HB-SHAPE-v2"
            or cmx_receipt["status"] != "completed" or cmx_receipt["experiment"] != "TK-OPEN-CMX-CODEC-v1"
            or cmx_receipt["assessed"]["planned_people"] != 20
            or any(file_sha256(external.OUTPUT / name) != cmx_receipt["files"][name] for name in CMX_FILES)):
        raise ValueError("single-color completion requires both verified parent panels")
    fit = source.OUTPUT / "fits" / TASK / "1301" / "done.json"
    if file_sha256(fit) != shape["training_receipts"][f"{TASK}/1301"]:
        raise ValueError("arithmetic fitting data receipt differs from the v4 parent")
    identity = dict(contract=file_sha256(CONFIG), runner=file_sha256(__file__), model=file_sha256(completion.__file__),
                    shape_summary=file_sha256(shape_path), cmx_summary=file_sha256(cmx), arithmetic_fit=file_sha256(fit),
                    fixed_panel=file_sha256(source.fixed.PANEL_DIR / "panel.json"),
                    cmx_inputs={name: cmx_receipt["files"][name] for name in CMX_FILES})
    return shape, json.loads(fit.read_text()), identity


def arithmetic_panels(shape, fit):
    fixed = source.fixed
    source.config()
    fixed.validate()
    receipt = json.loads((fixed.PANEL_DIR / "panel.json").read_text())
    population = fixed.ledger()
    if receipt["status"] != "completed" or receipt["identity"] != fixed.panel_identity():
        raise ValueError("arithmetic completion requires the frozen v4 panel receipt")
    site_names = tuple(fixed.expanded.CFG["sites"][TASK][1])
    if len(site_names) != 4:
        raise ValueError("registered arithmetic panel must contain four named sites")
    gain = receipt["gains"][TASK]
    panels = {}
    stats = shape["coverage"][TASK]
    for split, count_key in (("train", "training"), ("validation", "development")):
        full_meta = population.loc[population.split.eq(split)].reset_index(drop=True)
        take = np.flatnonzero(full_meta.task.eq(TASK))
        meta = full_meta.iloc[take].reset_index(drop=True)
        if (len(full_meta) != receipt["splits"][split]["rows"]
                or len(meta) != stats[f"{count_key}_events"] or meta.subject.nunique() != stats[f"{count_key}_people"]
                or not meta.dataset.eq(source.DATASETS[TASK]).all()):
            raise ValueError("arithmetic source event or person scope differs")
        with np.load(fixed.PANEL_DIR / f"{split}.npz", allow_pickle=False) as pack:
            np.testing.assert_array_equal(pack["events"], full_meta.id)
            wave = pack["hb"][take]  # Apply the recorded MA-only row selection before interpretation.
            scales = pack["scale"][take, 1]
        if wave.shape != (len(meta), 4, 15, 40) or not (scales > 0).all() or not gain > 0:
            raise ValueError("arithmetic optical coordinate differs from its source")
        native = (wave * (scales / np.asarray(gain, dtype=wave.dtype))[:, :, None, None]).reshape(-1, 60, 2)
        expected = fit["identity"]["wave_sha256"] if split == "train" else stats["development_wave_sha256"]
        if sha256(memoryview(np.ascontiguousarray(native)).cast("B")).hexdigest() != expected:
            raise ValueError("restored arithmetic waves differ from the frozen v4 observations")
        ledger = meta.iloc[np.repeat(np.arange(len(meta)), 20)].rename(columns={"id": "episode"}).reset_index(drop=True)
        ledger = ledger[["subject", "record", "episode", "condition", "hb_start"]].assign(
            site=np.tile(np.repeat(site_names, 5), len(meta)), clip=np.tile(np.arange(5), 4 * len(meta)),
            source_status="scored",
        )
        panels[split] = adjacent_pairs(ledger, native)
    return panels


def cmx_panel():
    ledger = pd.read_csv(external.OUTPUT / CMX_FILES[1])
    if (len(ledger) != 20 * 8 * 29 or set(ledger.subject) != set(external.ASSESSMENT)
            or set(ledger.site) != set(external.SITES) or set(ledger["clip"]) != set(range(29))):
        raise ValueError("CMx record support differs from the original 20-person assessment")
    with np.load(external.OUTPUT / CMX_FILES[0], allow_pickle=False) as pack:
        np.testing.assert_array_equal(pack["key"], ledger.loc[ledger.status.eq("scored"), ["subject", "site", "clip"]].to_numpy(dtype=str))
        waves = pack["measured"]
    ledger = ledger[["subject", "site", "clip", "status"]].rename(columns={"status": "source_status"})
    ledger = ledger.assign(record="ses-01", episode="task_block", condition="MA")
    return adjacent_pairs(ledger, waves)


def train_derangement(ledger):
    """Fix one in-person conditional derangement from event identities and timing."""
    donor = np.full(len(ledger), -1)
    for _, group in ledger.groupby(["subject", "site", "clip", "condition"], sort=True):
        rows = group.sort_values(["record", "hb_start", "episode"])
        idx = rows.index.to_numpy()
        episode, record, start = (rows[k].to_numpy() for k in ("episode", "record", "hb_start"))
        for shift in sorted(range(1, len(rows)), key=lambda n: (abs(n - len(rows) // 2), n)):
            paired = np.roll(np.arange(len(rows)), shift)
            if ((episode != episode[paired])
                    & ((record != record[paired]) | (np.abs(start - start[paired]) >= 30))).all():
                donor[idx] = idx[paired]
                break
    return donor


def held_donors(ledger):
    """Use another person's full visible input, matched to phase, site, and condition."""
    donor = np.full(len(ledger), -1)
    for _, group in ledger.groupby(["site", "clip", "condition"], sort=True):
        by_person = {p: x.index.to_numpy() for p, x in group.groupby("subject", sort=True)}
        people = tuple(by_person)
        if len(people) > 1:
            for j, person in enumerate(people):
                target = by_person[person]
                other = by_person[people[(j + 1) % len(people)]]
                donor[target] = other[np.arange(len(target)) % len(other)]
    return donor


def normalized(panel, visible):
    x = completion.normalize_bins(panel.samples[..., visible]).reshape(-1, 12)
    y = completion.normalize_bins(panel.samples[:, 1, :, 1 - visible])
    return x, y


def train_models(panel, visible, out):
    ledger = panel.scored
    x, y = normalized(panel, visible)
    donor = train_derangement(ledger)
    eligible = donor >= 0
    people = ledger.subject.to_numpy()[eligible]
    if not eligible.any() or len(set(people)) != ledger.subject.nunique():
        raise ValueError("incomplete person-matched training derangement for the single-color comparison")
    model_inputs = {
        "predictive": (x[eligible], y[eligible]),
        "mispaired": (x[eligible], y[donor[eligible]]),
        "current_only": (x[eligible, -6:], y[eligible]),
    }
    models, selections = {}, {}
    for name, (observations, target) in model_inputs.items():
        model = completion.fit_readout(observations, target, people, seed=SEED)
        path = out / f"{name}_book_local.npz"
        save_npz_atomic(path, **model.arrays())
        with np.load(path, allow_pickle=False) as saved:
            models[name] = completion.CompletionReadout.from_arrays(saved)
        np.testing.assert_array_equal(model.predict(observations), models[name].predict(observations))
        selections[name] = dict(book_sha256=file_sha256(path), penalty=float(model.penalty),
            family="radial_basis_augmented" if len(model.landmarks) else "linear", cv_mse=model.cv_errors.tolist(),
            training_rows=int(eligible.sum()), people=len(set(people)), visible_coordinates=observations.shape[1])
    return models, selections, eligible


def packet_predictions(models, x, donor, path):
    """The receiving pass reads verified nibbles and fitted books, never waveforms."""
    matched = np.flatnonzero(donor >= 0)
    packet_specs = {
        "predictive": (models["predictive"], x, "predictive"),
        "visible_book": (models["predictive"], x, "visible"),
        "mispaired": (models["mispaired"], x, "predictive"),
        "current_only": (models["current_only"], x[:, -6:], "predictive"),
    }
    if len(matched):
        packet_specs["held_donor"] = (models["predictive"], x[donor[matched]], "predictive")
    ids = {}
    for name, (model, seen, mode) in packet_specs.items():
        raw = model.encode(seen, mode)
        if raw.shape != (len(seen),) or ((raw < 0) | (raw >= 16)).any():
            raise ValueError("single-color sender emitted a code exceeding four bits")
        ids[name] = raw.astype(np.uint8)
    save_npz_atomic(path, **{name: pack4(indices) for name, indices in ids.items()})
    reconstructions, wire = {}, {}
    with np.load(path, allow_pickle=False) as received:
        for name, (model, seen, mode) in packet_specs.items():
            payload = received[name]
            decoded = unpack4(payload, len(seen))
            np.testing.assert_array_equal(decoded, ids[name])
            reconstructions[name] = model.decode(decoded, mode)
            wire[name] = dict(bits_per_slot=4, slots=len(seen), packed_bytes=payload.nbytes)
    return reconstructions, wire, matched


def person_loss(ledger, loss):
    keys = ["subject", "record", "episode", "site"]
    values = ledger[keys].assign(loss=np.asarray(loss)).groupby(keys).loss.mean()
    return values.groupby(level=keys[:-1]).mean().groupby(level=keys[:2]).mean().groupby(level="subject").mean()


def contrast(reference, candidate):
    pd.testing.assert_index_equal(reference.index, candidate.index)
    values = (reference - candidate).to_numpy()
    if not len(values):
        raise ValueError("no common people for the matched color completion contrast")
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(values), size=(4000, len(values)))
    ci = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return dict(people=len(values), gain=float(np.mean(values)), favorable=int((values > 0).sum()), ci95=ci.tolist())


def score_panel(panel, visible, models, out, role):
    ledger = panel.scored
    x, y = normalized(panel, visible)
    seen = x[:, -6:]
    donors = held_donors(ledger)
    decoded, wire, matched = packet_predictions(models, x, donors, out / f"{role}_packets_local.npz")
    hidden = {name: value[:, 1] for name, value in decoded.items()}
    hidden.update(continuous=models["predictive"].predict(x), zero=np.zeros_like(y), positive=seen, negative=-seen)
    loss, rows = {}, []
    for method, z in hidden.items():
        idx = matched if method == "held_donor" else np.arange(len(y))
        current = ledger.iloc[idx]
        loss[method] = person_loss(current, np.square(z - y[idx]).mean(axis=1))
        labels = loss[method].rename("hidden_shape_mse").to_frame()
        if method in decoded:
            labels["visible_shape_mse"] = person_loss(current, np.square(decoded[method][:, 0] - seen[idx]).mean(axis=1))
        rows.append(labels.assign(method=method))
    pd.concat(rows).to_csv(out / f"{role}_people_local.csv", index_label="subject")
    comparisons, differences = {}, []
    for name, reference in loss.items():
        if name == "predictive":
            continue
        baseline = loss["predictive"] if name != "held_donor" else person_loss(
            ledger.iloc[matched], np.square(hidden["predictive"][matched] - y[matched]).mean(axis=1))
        comparisons[name] = contrast(reference, baseline)
        differences.append((reference - baseline).rename("gain").to_frame().assign(reference=name))
    pd.concat(differences).to_csv(out / f"{role}_gains_local.csv", index_label="subject")
    if matched.size:
        local_donors = ledger.iloc[matched][SLOT].reset_index(drop=True).assign(
            donor_subject=ledger.iloc[donors[matched]].subject.to_numpy())
        local_donors.to_csv(out / f"{role}_donors_local.csv", index=False)
    rng = np.random.default_rng(SEED)
    hard = int(np.argmax(np.square(hidden["visible_book"] - y).mean(axis=1)))
    cases = np.array([0, rng.integers(len(y)), hard])
    save_npz_atomic(out / f"{role}_cases_local.npz", key=ledger.iloc[cases][SLOT].to_numpy(dtype=str),
        choice=np.array(["fixed_first", "seeded_uniform", "largest_equal_rate_visible_book_error"]),
        history=x[cases, :6], visible=seen[cases], measured_hidden=y[cases],
        **{name: pred[cases] for name, pred in hidden.items() if name != "held_donor"})
    return dict(
        planned_rows=len(panel.ledger), scored_rows=len(ledger), people=ledger.subject.nunique(),
        pair_status=panel.ledger.pair_status.value_counts().to_dict(),
        parent_status=panel.ledger.source_status.value_counts().to_dict(),
        flat_visible_current=int(np.count_nonzero(~np.any(seen, axis=1))),
        flat_visible_history=int(np.count_nonzero(~np.any(x[:, :6], axis=1))),
        flat_hidden_current=int(np.count_nonzero(~np.any(y, axis=1))),
        matched_donor_rows=len(matched), matched_donor_people=ledger.iloc[matched].subject.nunique(),
        hidden_shape_mse={name: float(values.mean()) for name, values in loss.items()},
        visible_shape_mse={name: float(person_loss(ledger.iloc[matched] if name == "held_donor" else ledger,
            np.square(values[:, 0] - (seen[matched] if name == "held_donor" else seen)).mean(axis=1)).mean())
                           for name, values in decoded.items()},
        wire=wire, paired_predictive_gains=comparisons,
    )


def direction(train, evaluations, visible, root_out):
    label = f"{COLORS[visible]}_to_{COLORS[1 - visible]}"
    out = root_out / label
    out.mkdir(exist_ok=True)
    models, selections, fit_rows = train_models(train, visible, out)
    train.scored[SLOT].assign(fit_common_derangement=fit_rows).to_csv(out / "train_admission_local.csv", index=False)
    print(f"{label}: fitted {int(fit_rows.sum())} equal-support source slots", flush=True)
    return label, dict(selections=selections, evaluations={
        role: score_panel(panel, visible, models, out, role) for role, panel in evaluations.items()
    })


def run(workers):
    shape, fit, identity = load_contract()
    with owner_lock(OUT), threadpool_limits(limits=1):
        summary = OUT / "summary.json"
        if summary.exists():
            existing = json.loads(summary.read_text())
            if existing["identity"] != identity or any(file_sha256(OUT / name) != dig
                    for name, dig in existing["files"].items()):
                raise ValueError("retained color completion differs from the frozen fit")
            return
        atomic_json(OUT / "run_status.json", dict(status="running", identity=identity))
        try:
            source_panels = arithmetic_panels(shape, fit)
            train = source_panels["train"]
            evaluations = dict(source_validation=source_panels["validation"], cmx_external=cmx_panel())
            for role, panel in dict(train=train, **evaluations).items():
                panel.ledger.drop(columns=["hb_start"], errors="ignore").to_csv(OUT / f"{role}_support_local.csv", index=False)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(direction, train, evaluations, visible, OUT) for visible in range(2)]
                directions = dict(job.result() for job in jobs)
            retained = {str(path.relative_to(OUT)): file_sha256(path)
                        for path in [*OUT.glob("*_support_local.csv"), *OUT.glob("Hb?_to_Hb?/*_local.*")]}
            atomic_json(summary, dict(status="completed", experiment_id=EXPERIMENT, identity=identity,
                directions=directions, files=retained, seed=SEED, primary="HbO_to_HbR",
                source_training=dict(slots=len(train.scored), people=train.scored.subject.nunique(),
                                     pair_status=train.ledger.pair_status.value_counts().to_dict()),
                time_support="six-bin visible prior and current; hidden normalized current clip only",
                inference="only visible measurements at sender; installed book and packed nibbles at receiver"))
            atomic_json(OUT / "run_status.json", dict(status="completed", identity=identity))
        except BaseException as error:
            atomic_json(OUT / "run_status.json", dict(status="failed", identity=identity,
                failure=f"{type(error).__name__}: {error}"))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    run(parser.parse_args().workers)
