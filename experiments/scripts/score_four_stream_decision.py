"""Select on held training people and audit public MA/WG decision replays."""

import argparse
from hashlib import sha256
from itertools import product
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from sklearn.metrics import f1_score
import yaml

import score_four_stream_downstream as downstream
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256, write_json


ROOT = downstream.ROOT
RUN = downstream.SUITE / "20261202_v4"
FITS = RUN / "decision_reader"
RETAINED = downstream.SUITE / "20261201_v3" / "shared_task_reader"
TASKS = tuple(downstream.TASK_LABELS)
PERSON = downstream.PERSON_COLUMNS
EVENT = downstream.EVENT_COLUMNS
OUTPUTS = ("eeg", "hb", "fused")
PARENTS = ("original", "independent")
ROLES = ("candidate", "control")
A_ARMS = ("baseline", "fusion", "fusion_aux", "wide")
MONITOR_SEED = 1201
LANDMARKS = (1, 2, 4, 8)
SIMPLICITY_MARGIN = 0.005
METRICS = ["ba", "macro_f1", "nll", "brier", "confidence"]
RAW_CONTROLS = ("raw_ordered", "raw_eeg", "raw_hb", "raw_late_fusion", "raw__weighted")
MATCHED_CONTROLS = ("fusion__full", "eeg__full", "hb__full", "late")
SEEDS = (1201, 1217)


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):
    partial = path.with_suffix(".partial")
    write_json(partial, data)
    partial.replace(path)


def save_csv(path, frame):
    partial = path.with_suffix(".partial")
    frame.to_csv(partial, index=False, compression="gzip" if path.suffix == ".gz" else None)
    partial.replace(path)


def checked_file(folder, name, digest):
    path = folder / name
    if not digest or not path.is_file() or file_sha256(path) != digest:
        raise ValueError(f"file and receipt differ: {path}")
    return path


def fit_path(parent, role, arm, seed, scope):
    return FITS / parent / role / arm / f"seed_{seed}" / scope


def fit_receipt(folder, parent, role, arm, seed, scope):
    fit = read_json(folder / "fit.json")
    identity = fit["identity"]
    signature = (identity["parent"], identity["role"], identity["arm"], identity["seed"], identity["scope"])
    if fit["status"] != "completed" or signature != (parent, role, arm, seed, scope):
        raise ValueError(f"invalid fit identity: {folder}")
    expected_epochs = 1 if scope.startswith("pilot") else LANDMARKS[-1]
    if fit["epochs"] != expected_epochs:
        raise ValueError(f"nonterminal fit: {folder}")
    return fit


def monitor_choice(curves, priority, margin=SIMPLICITY_MARGIN):
    """Take the simplest arm within the margin of the best held-person BA."""
    held = curves.loc[curves.scope.eq("held_training_person") & curves.output.eq("fused")].copy()
    keys = ["task", "epoch", *PERSON]
    if (set(held.arm) != set(priority) or not held.events.gt(0).all()
            or not held[["ba", "nll"]].apply(np.isfinite).all().all()
            or not held.ba.between(0, 1).all() or not held.nll.ge(0).all()
            or held.duplicated(["arm", *keys]).any()):
        raise ValueError("invalid held-training-person scores")
    indexed = {arm: held.loc[held.arm.eq(arm)].set_index(keys).sort_index() for arm in priority}
    anchor = indexed[priority[0]].events
    if (set(anchor.index.get_level_values("epoch")) != set(LANDMARKS)
            or set(anchor.index.get_level_values("task")) != set(TASKS)
            or any(not results.events.equals(anchor) for results in indexed.values())):
        raise ValueError("training monitor folds, epochs, or event counts differ across arms")
    unique = anchor.index.to_frame(index=False)
    if (unique.groupby(["task", *PERSON]).epoch.nunique().ne(len(LANDMARKS)).any()
            or unique.groupby("task").size().lt(2 * len(LANDMARKS)).any()):
        raise ValueError("the held-training-person sample is incomplete")
    terminal = held.loc[held.epoch.eq(LANDMARKS[-1])]
    by_task = terminal.groupby(["arm", "task"], as_index=False).agg(
        people=("subject", "size"), events=("events", "sum"), ba=("ba", "mean"), nll=("nll", "mean"))
    joint = by_task.groupby("arm")[["ba", "nll"]].mean().loc[list(priority)]
    joint["inside_ba_margin"] = joint.ba.ge(joint.ba.max() - margin - 1e-12)
    chosen = joint.index[joint.inside_ba_margin][0]
    return dict(selected=chosen, ba_margin=margin, priority=list(priority), epoch=LANDMARKS[-1],
                per_task=by_task.to_dict("records"), joint=joint.reset_index().to_dict("records"))


def selection(stage, priority):
    incumbent = A_ARMS[0] if stage == "select" else read_json(FITS / "selection.json")["selected"]
    priority = tuple(priority or (A_ARMS if stage == "select" else (incumbent, "b1_gate", "b1_generic")))
    if len(priority) != len(set(priority)) or not priority or incumbent not in priority:
        raise ValueError("selection needs a unique priority including the incumbent")
    target = FITS / ("selection.json" if stage == "select" else "selection_b.json")
    with owner_lock(FITS, target.stem):
        curves, hashes = [], {}
        for arm in priority:
            folder = fit_path("original", "candidate", arm, MONITOR_SEED, "monitor")
            fit = fit_receipt(folder, "original", "candidate", arm, MONITOR_SEED, "monitor")
            path = checked_file(folder, "curves.csv", fit["curves_sha256"])
            curves.append(pd.read_csv(path).assign(arm=arm))
            hashes[arm] = dict(curves_sha256=fit["curves_sha256"], fit_sha256=file_sha256(folder / "fit.json"))
        chosen = monitor_choice(pd.concat(curves, ignore_index=True), priority)
        payload = dict(status="completed", stage=stage, incumbent=incumbent, parent="original", role="candidate",
                       seed=MONITOR_SEED, data="held_training_person", fit_artifacts=hashes, **chosen)
        if target.exists() and read_json(target) != payload:
            raise ValueError(f"selection already frozen: {target}")
        save_json(target, payload)
    print(json.dumps(payload, ensure_ascii=False))


def validation_probabilities(frame, task):
    """Validate exported logits, fixed fusion, and class probabilities."""
    if not frame.split.eq("validation").all() or set(frame.output) != set(OUTPUTS):
        raise ValueError("expected E/H/fused on the public validation split")
    fields = ["logit_0", "logit_1"]
    scores = {name: frame.loc[frame.output.eq(name)].set_index("id").sort_index() for name in OUTPUTS}
    expected = (scores["eeg"][fields] + scores["hb"][fields]) / 2
    if not expected.index.equals(scores["fused"].index) or not np.allclose(
            scores["fused"][fields], expected, rtol=1e-5, atol=2e-6):
        raise ValueError("fused logits differ from the mean of the two heads")
    probabilities = softmax(frame[fields].to_numpy(dtype=float), axis=1)
    if (not np.isfinite(probabilities).all()
            or not np.allclose(frame[["prob_0", "prob_1"]], probabilities, rtol=1e-5, atol=2e-7)
            or not np.array_equal(np.asarray(downstream.TASK_LABELS[task])[probabilities.argmax(1)],
                                  frame.prediction)):
        raise ValueError("saved predictions do not match logits")
    truth = frame.condition.eq(downstream.TASK_LABELS[task][1]).to_numpy(dtype=np.int64)
    log_probabilities = log_softmax(frame[fields].to_numpy(dtype=float), axis=1)
    return frame.assign(prob_active=probabilities[:, 1],
                        log_prob_true=log_probabilities[np.arange(len(frame)), truth])


def score_variant(frame, expected, task):
    """Compute metrics with each supported person's classes weighted equally for BA and NLL."""
    scored = downstream.event_scores(frame, expected, task)
    labels = downstream.TASK_LABELS[task]
    active = frame.condition.eq(labels[1]).to_numpy(dtype=float)
    pred = frame.prediction.eq(labels[1])
    p = frame.prob_active.to_numpy(dtype=float)
    if not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("invalid event probabilities")
    if "log_prob_true" in frame:
        nll = -frame.log_prob_true.to_numpy(dtype=float)
        if not np.isfinite(nll).all() or (nll < 0).any():
            raise ValueError("invalid true-class log probabilities")
    else:
        p_true = np.where(active, p, 1 - p)
        nll = -np.log(p_true.clip(1e-15, 1))
    output = frame.assign(nll=nll,
                          confidence=np.where(pred, p, 1 - p), brier=(p - active) ** 2)
    class_average = output.groupby([*PERSON, "condition"])[["nll", "confidence", "brier"]].mean()
    scored = scored.join(class_average.groupby(PERSON).mean())
    confusion = (output.groupby([*PERSON, "condition", "prediction"]).size().rename("events")
                 .reindex(pd.MultiIndex.from_tuples(
                     [(*person, condition, prediction) for person in scored.index
                      for condition, prediction in product(labels, repeat=2)],
                     names=[*PERSON, "condition", "prediction"]), fill_value=0).reset_index())
    return scored.reset_index(), confusion


def decision_errors(frame, task):
    """Summarize fusion gains and errors conditional on agreement of the two heads."""
    predictions = frame.pivot(index=EVENT, columns="output", values="prediction").reset_index()
    truth = predictions.condition
    predictions["heads_disagree"] = predictions.eeg.ne(predictions.hb)
    predictions["all_wrong"] = predictions[list(OUTPUTS)].ne(truth, axis=0).all(axis=1)
    for head in ("eeg", "hb"):
        predictions[f"fused_corrects_{head}"] = predictions.fused.eq(truth) & predictions[head].ne(truth)
        predictions[f"fused_loses_{head}"] = predictions.fused.ne(truth) & predictions[head].eq(truth)
    columns = ["heads_disagree", "all_wrong", "fused_corrects_eeg", "fused_loses_eeg",
               "fused_corrects_hb", "fused_loses_hb"]
    tallies = predictions.groupby(PERSON)[columns].sum()
    tallies["events"] = predictions.groupby(PERSON).size()
    for column in columns:
        tallies[f"{column}_fraction"] = tallies[column] / tallies.events
    return tallies.reset_index().assign(task=task)


def retained_controls(parent, expected):
    """Load only independently verified A6 archives on the identical development panel."""
    verification = read_json(RETAINED / "verification.json")
    if verification["status"] != "completed" or not verification["by_parent"][parent]["task_checkpoint_sha_verified"]:
        raise ValueError("A6 archive has no passing verification")
    hashes = verification["by_parent"][parent]["files"]
    path = checked_file(RETAINED / parent, "predictions.csv.gz", hashes["predictions.csv.gz"])
    summary = read_json(checked_file(RETAINED / parent, "summary.json", hashes["summary.json"]))
    case_path = checked_file(RETAINED / "original", "case_predictions.csv",
                             verification["by_parent"]["original"]["files"]["case_predictions.csv"])
    task_fields = [f"score_{label}" for label in ("BL", "MA", "WG")]
    source = pd.read_csv(path, usecols=[*EVENT, "scope", "method", "reader_seed", "prediction",
                                       "score_origin", *task_fields])
    rows = source.loc[source.scope.eq("people") & source.task.isin(TASKS)]
    d1 = RETAINED.parent / ("joint_alpha" if parent == "original" else "joint_alpha_independent_parent")
    d1_verified = read_json(d1 / "verification.json")
    if d1_verified["status"] != "passed":
        raise ValueError("retained D1 hard-ID references lack verification")
    d1_scores = {}
    for task in TASKS:
        key = task if parent == "original" else f"independent_{task}"
        path = checked_file(d1 / "evaluation" / task, "task_predictions.csv.gz", summary["references"][key])
        frame = pd.read_csv(path)
        d1_scores[task] = frame.loc[frame.scope.eq("people")]
    people, cases = [], []
    case_ids = pd.read_csv(case_path)[["id", "task", "example"]].drop_duplicates()
    if case_ids.id.duplicated().any() or set(case_ids.example) != {"Fixed", "Random", "Difficult"}:
        raise ValueError("A6 fixed case roster disagrees with its case classes")
    for task, role in product(TASKS, ROLES):
        cohort = expected.loc[expected.task.eq(task)]
        methods = {
            **{m: (m, 0) for m in RAW_CONTROLS},
            **{f"hard_id_{m}": (f"{role}_{m}", 0) for m in MATCHED_CONTROLS},
            **{f"a6_fresh_cross_{seed}": (f"{role}__fresh_cross", seed) for seed in SEEDS},
            **{f"a6_fresh_no_cross_{seed}": (f"{role}__fresh_no_cross", seed) for seed in SEEDS},
        }
        for display, (method, seed) in methods.items():
            picked = rows.loc[rows.task.eq(task) & rows.method.eq(method) & rows.reader_seed.eq(seed)].copy()
            coordinates = [f"score_{label}" for label in downstream.TASK_LABELS[task]]
            reference_lineage = "retained"
            if display.startswith("hard_id_"):
                arm = "alpha" if role == "candidate" else "waveform"
                source_method = f"{arm}_{display.removeprefix('hard_id_')}"
                original = d1_scores[task].loc[d1_scores[task].method.eq(source_method)]
                fields = ["id", "prediction", *coordinates]
                pd.testing.assert_frame_equal(picked[fields].sort_values("id").reset_index(drop=True),
                                              original[fields].sort_values("id").reset_index(drop=True),
                                              rtol=1e-10, atol=1e-10)
                reference_lineage = "verified_same_hard_ids"
            elif parent == "independent" and role == "candidate" and display.startswith("a6_"):
                reference_lineage = "historical_aliased"
            scores = picked[coordinates].to_numpy(dtype=float)
            origins = set(picked.score_origin)
            if origins == {"full_supervised_logits"}:
                picked["prob_active"] = softmax(scores, axis=1)[:, 1]
                truth = picked.condition.eq(downstream.TASK_LABELS[task][1]).to_numpy(dtype=np.int64)
                picked["log_prob_true"] = log_softmax(scores, axis=1)[np.arange(len(scores)), truth]
                metrics, _ = score_variant(picked, cohort, task)
            elif (len(origins) == 1 and origins <= {"capacity", "weighted", "ordered_hard_id", "matched_ordered_hard_id"}
                  and np.isfinite(scores).all() and np.allclose(scores.sum(1), 1.)):
                # Regression class coordinates can leave [0, 1]. Their argmax is
                # a fixed reference, but calibration comparisons need probabilities.
                picked["prob_active"] = np.nan
                metrics = downstream.event_scores(picked, cohort, task).reset_index().assign(
                    nll=np.nan, confidence=np.nan, brier=np.nan)
            else:
                raise ValueError(f"unknown retained score scale for {parent}/{task}/{method}")
            tags = dict(parent=parent, role=role, task=task, reference=display, retained_method=method,
                        reference_seed=seed, reference_lineage=reference_lineage)
            people.append(metrics.assign(**tags))
            picked["legacy_score_active"] = scores[:, 1]
            events = picked[[*EVENT, "prediction", "prob_active", "legacy_score_active", "score_origin"]].merge(
                case_ids, on=["task", "id"], how="inner", validate="one_to_one")
            cases.append(events.assign(**tags))
    return pd.concat(people, ignore_index=True), pd.concat(cases, ignore_index=True), case_ids


def pair(candidate, reference, margins):
    """Pair by person on a previously checked identical event ledger."""
    if any(not columns[PERSON].notna().all().all() for columns in (candidate, reference)):
        raise ValueError("missing participant identity")
    data, stats = downstream.compare_people(candidate.set_index(PERSON),
                                             reference.set_index(PERSON), margins)
    for metric in METRICS[2:]:
        data[f"delta_{metric}"] = data[f"{metric}_candidate"] - data[f"{metric}_reference"]
        delta = data[f"delta_{metric}"]
        stats[f"delta_{metric}"] = float(delta.mean()) if delta.notna().all() else None
    rng = np.random.default_rng(61202)
    sample = rng.integers(len(data), size=(2000, len(data)))
    for metric in ("ba", "macro_f1", "nll"):
        delta = data[f"delta_{metric}"]
        if delta.notna().all():
            lo, hi = np.quantile(delta.to_numpy()[sample].mean(1), (.025, .975))
            stats[f"{metric}_bootstrap_low"], stats[f"{metric}_bootstrap_high"] = float(lo), float(hi)
    return data, stats


def comparisons(people, controls, selected, margins):
    contrast_rows, summaries = [], []
    fused = people.loc[people.output.eq("fused")]
    for (parent, role, arm, seed, task), values in fused.groupby(["parent", "role", "arm", "seed", "task"]):
        inherited = controls.loc[controls.parent.eq(parent) & controls.role.eq(role) & controls.task.eq(task)]
        references = {f"legacy/{ref}": frame for ref, frame in inherited.groupby("reference")
                      if int(frame.reference_seed.iloc[0]) in (0, seed)}
        local = fused.loc[fused.parent.eq(parent) & fused.role.eq(role) & fused.seed.eq(seed) & fused.task.eq(task)]
        local_refs = {"baseline", selected, "b1_generic", "b1_gate_paired_only", "b1_gate"}
        if arm in {"transfer", "current", "current_mismatch"}:
            local_refs.update(("transfer", "current", "current_mismatch"))
        for local_arm in local_refs - {None, arm}:
            frame = local.loc[local.arm.eq(local_arm)]
            if len(frame):
                references[f"v4/{local_arm}"] = frame
        matched = fused.loc[fused.parent.eq(parent) & fused.role.eq("control") & fused.seed.eq(seed)
                            & fused.task.eq(task) & fused.arm.eq(arm)]
        if role == "candidate" and len(matched):
            references["v4/matched_waveform"] = matched
        own_heads = people.loc[people.parent.eq(parent) & people.role.eq(role) & people.arm.eq(arm)
                               & people.seed.eq(seed) & people.task.eq(task) & people.output.ne("fused")]
        references |= {f"head/{head}": rows for head, rows in own_heads.groupby("output")}
        for name, ref in sorted(references.items()):
            rows, stats = pair(values[[*PERSON, "events", *METRICS]], ref[[*PERSON, "events", *METRICS]], margins)
            lineage = ref.reference_lineage.iloc[0] if "reference_lineage" in ref else "v4"
            if lineage == "historical_aliased":
                stats.update(primary_pass=None, noninferior=None)
            tags = dict(parent=parent, role=role, arm=arm, seed=seed, task=task, reference=name,
                        reference_lineage=lineage, eligible_reference=lineage != "historical_aliased")
            contrast_rows.append(rows.assign(**tags))
            summaries.append(dict(**tags, **stats))
    return pd.concat(contrast_rows, ignore_index=True), pd.DataFrame(summaries)


def register_fit(parent, role, arm, seed, scope):
    folder = fit_path(parent, role, arm, seed, scope)
    register = dict(parent=parent, role=role, arm=arm, seed=seed, scope=scope,
                    family="supervised", fit_split="train",
                    score_split="validation" if scope == "complete" else None,
                    folder=str(folder.relative_to(ROOT)), fit_status="missing", score_status="pending")
    if not (folder / "fit.json").exists():
        register["fit_status"] = "interrupted_or_running" if (folder / "model.pt").exists() else "pending"
        return register, None, None, None
    fit = fit_receipt(folder, parent, role, arm, seed, scope)
    checked_file(folder, "model.pt", fit["checkpoint_sha256"])
    curves = checked_file(folder, "curves.csv", fit["curves_sha256"])
    draws = checked_file(folder, "draws.csv", fit["draws_sha256"])
    identity = fit["identity"]
    panel = identity["panel"]
    metadata = {key: value for key, value in fit.items()
                if key != "identity" and isinstance(value, (int, float, str, bool))}
    register.update(metadata, fit_status="completed", fit_sha256=file_sha256(folder / "fit.json"),
                    identity_sha256=sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                    tokenizer_sha256=panel["tokenizer_sha256"], Hb_model_state_sha256=panel["Hb_model_state_sha256"],
                    task_hard_ids=json.dumps(panel["task_hard_ids"], sort_keys=True),
                    dictionaries=json.dumps(panel["dictionaries"], sort_keys=True),
                    support=json.dumps(fit.get("support"), sort_keys=True),
                    initialization=json.dumps(identity["initialization"], sort_keys=True),
                    design=json.dumps(identity["design"], sort_keys=True), config_sha256=identity["config_sha256"])
    scores = None
    if scope == "complete" and (folder / "scores.json").exists():
        receipt = read_json(folder / "scores.json")
        if (receipt["status"] != "completed" or receipt["identity"] != identity
                or receipt["checkpoint_sha256"] != fit["checkpoint_sha256"]):
            raise ValueError(f"score and fit use different checkpoints: {folder}")
        scores = pd.read_csv(checked_file(folder, "predictions.csv.gz", receipt["predictions_sha256"]),
                             dtype={"subject": str, "record": str, "id": str})
        if len(scores) != receipt["rows"] or scores.id.nunique() != receipt["events"]:
            raise ValueError(f"unexpected replay size: {folder}")
        register.update(score_status="completed", predictions_sha256=receipt["predictions_sha256"],
                        replay_events=receipt["events"], score_sha256=file_sha256(folder / "scores.json"))
    elif scope != "complete":
        register["score_status"] = "training_only"
    return register, pd.read_csv(curves), pd.read_csv(draws), scores


def draw_match(draws, registry):
    scoped = registry.loc[registry.fit_status.eq("completed") & registry.family.eq("supervised"),
                          ["parent", "role", "arm", "seed", "scope", "design"]].copy()
    scoped["support"] = scoped.design.map(
        lambda source: "donor_eligible" if json.loads(source).get("pairing") in {"paired_only", "mismatched"} else "full")
    matched = draws.merge(scoped.drop(columns="design").rename(columns={"scope": "fit_scope"}),
                          on=["parent", "role", "arm", "seed", "fit_scope"], validate="many_to_one")
    keys = ["parent", "fit_scope", "support", "task", "seed", "epoch"]
    check = matched.groupby(keys, as_index=False).agg(
        jobs=("arm", "size"), draws=("draws", "first"), count_options=("draws", "nunique"),
        schedule_options=("exact_draw_ids_sha256", "nunique"))
    if check.count_options.ne(1).any() or check.schedule_options.ne(1).any():
        raise ValueError("planned matched fits do not have identical draw schedules")
    return check


def plot_curves(path, curves):
    curves = curves.loc[curves.output.eq("fused") & curves.fit_scope.eq("monitor")
                        & curves.scope.eq("held_training_person") & curves.role.eq("candidate")]
    if curves.empty:
        return
    fig, axes = plt.subplots(len(TASKS), 2, figsize=(10, 6), constrained_layout=True)
    for row, task in enumerate(TASKS):
        for column, metric in enumerate(("ba", "nll")):
            ax = axes[row, column]
            for (parent, arm, seed), group in curves.loc[curves.task.eq(task)].groupby(["parent", "arm", "seed"]):
                line = group.groupby("epoch")[metric].mean()
                label = arm if parent == "original" and seed == MONITOR_SEED else f"{arm} {parent} {seed}"
                ax.plot(line.index, line, marker="o", label=label)
            ax.set(title=task, xlabel="Full training epochs", ylabel=metric.upper(), xticks=LANDMARKS)
            if row == column == 0:
                ax.legend(fontsize=7, frameon=False, ncols=2)
    destination = path.with_suffix(".partial")
    fig.savefig(destination, format="png", dpi=220)
    plt.close(fig)
    destination.replace(path)


def discover_jobs(parent, requested_arms):
    for folder in sorted((FITS / parent).glob("*/*/seed_*/*")):
        relative = folder.relative_to(FITS / parent)
        role, arm, seed_token, scope = relative.parts
        if not folder.is_dir() or role not in ROLES or scope not in {"complete", "monitor", "pilot", "pilot_monitor"}:
            continue
        if not requested_arms or arm in requested_arms:
            yield parent, role, arm, int(seed_token.removeprefix("seed_")), scope


def register_pretraining():
    """Record terminal and interrupted masked fits in the same campaign register."""
    root = RUN / "pretraining"
    registered = []
    for folder in sorted(root.glob("*/*/seed_*/*")):
        role, pairing, seed_token, scope = folder.relative_to(root).parts
        if (not folder.is_dir() or role not in ROLES
                or scope not in {"complete", "monitor", "pilot"}):
            continue
        register = dict(parent="original", role=role, arm=f"masked_{pairing}",
                        seed=int(seed_token.removeprefix("seed_")), scope=scope, family="masked",
                        folder=str(folder.relative_to(ROOT)), fit_split="train", score_status="pretraining_only")
        receipt = folder / "done.json"
        if receipt.exists():
            record = read_json(receipt)
            if record["status"] != "completed":
                raise ValueError(f"unexpected pretraining receipt state: {folder}")
            checked_file(folder, "checkpoint.pt", record["checkpoint_sha256"])
            register.update({key: value for key, value in record.items()
                             if key != "identity" and isinstance(value, (int, float, str, bool))})
            register.update(fit_status="completed", fit_sha256=file_sha256(receipt),
                            initialization=json.dumps(record["identity"], sort_keys=True),
                            support=json.dumps(record.get("coverage"), sort_keys=True))
        else:
            register["fit_status"] = "interrupted_or_running" if (folder / "checkpoint.pt").exists() else "pending"
        registered.append(register)
    return registered


def transfer_rows(folder, plan, arms):
    """Register only the source-only fits owned by this transfer folder."""
    plan_sha = file_sha256(folder / "plan.json")
    path = folder / "summary.json"
    transfer = read_json(path) if path.exists() else {}
    if transfer and (transfer["status"] != "completed" or transfer["plan_sha256"] != plan_sha):
        raise ValueError("transfer evidence does not match its recorded plan")
    if transfer and "original_baseline_checkpoint_sha256" in plan:
        if transfer["checkpoint_sha256"]["baseline"] != plan["original_baseline_checkpoint_sha256"]:
            raise ValueError("supplemental transfer replay changed the source baseline")
    means = {(row["arm"], row["task"]): row for row in transfer.get("task_means", [])}
    for arm in arms:
        output = folder / "fits" / arm
        receipt = output / "fit.json"
        fit = read_json(receipt) if receipt.exists() else {}
        bind = fit.get("identity", {})
        if transfer and fit.get("status") != "completed":
            raise ValueError(f"completed transfer scoring has no completed fit: {output}")
        if fit:
            if (bind["arm"] != arm or bind["scope"] != "source_only"
                    or bind["transfer_plan_sha256"] != plan_sha or fit["epochs"] != plan["supervised_epochs"]):
                raise ValueError(f"source-only fit changed: {output}")
            checked_file(output, "model.pt", fit["checkpoint_sha256"])
            if "checkpoint_sha256" in transfer and fit["checkpoint_sha256"] != transfer["checkpoint_sha256"][arm]:
                raise ValueError(f"transfer replay and source fit disagree: {arm}")
        yield dict(parent="original", role="candidate", arm=arm, seed=plan["seed"],
                   scope="MA_source_only", family="transfer", fit_split="train",
                   score_split="validation", epochs=plan["supervised_epochs"],
                   folder=str(output.relative_to(ROOT)), fit_status=fit.get("status", "pending"),
                   score_status=transfer.get("status", "pending"), checkpoint_sha256=fit.get("checkpoint_sha256"),
                   tokenizer_sha256=bind.get("panel", {}).get("tokenizer_sha256"),
                   evidence=str(path.relative_to(ROOT)) if transfer else None,
                   **{f"{task}_{metric}": means[arm, task][metric] for task in TASKS
                      for metric in METRICS if (arm, task) in means})


def register_extensions():
    """Link the measured B2 admission diagnostic and separately scored transfer."""
    registered = []
    path = RUN / "alpha_accessibility" / "summary.json"
    if path.exists():
        result = read_json(path)
        if result["status"] != "completed":
            raise ValueError("invalid B2 admission diagnostic")
        bind = result["identity"]
        registered.append(dict(parent="original", role="candidate", arm=bind["arm"], seed=bind["seed"],
                               scope="MA_training_diagnostic", family="B2_admission", fit_split="train",
                               score_split="held_training_person", fit_status="completed",
                               score_status="eligible" if result["b2_eligible"] else "descriptor_not_admitted",
                               checkpoint_sha256=bind["reader_sha256"], tokenizer_sha256=bind["tokenizer_sha256"],
                               evidence=str(path.relative_to(ROOT))))
    root = RUN / "transfer"
    plan_path = root / "plan.json"
    if plan_path.exists():
        plan = read_json(plan_path)
        base = list(transfer_rows(root, plan, plan["arms"]))
        registered.extend(base)
        supplement = root / "wide_supplement_v1"
        if (supplement / "plan.json").exists():
            followup = read_json(supplement / "plan.json")
            baseline = next((row for row in base if row["arm"] == "baseline"), {})
            if (followup["arms"] != ["baseline", "wide"] or "wide" in plan["arms"]
                    or followup["original_transfer_plan_sha256"] != file_sha256(plan_path)
                    or followup["original_baseline_checkpoint_sha256"] != baseline.get("checkpoint_sha256")
                    or any(followup[name] != plan[name] for name in ("seed", "supervised_epochs"))):
                raise ValueError("width follow-up has a different baseline or duplicates a source fit")
            registered.extend(transfer_rows(supplement, followup, ("wide",)))
    return registered


def summarize(parents, requested_arms):
    # The v1 loader asserts this is the expanded public train/validation ledger.
    from train_fixed_span_reader import ledger

    support = downstream.validation_support(ledger())
    contract = yaml.safe_load(downstream.CONFIG.read_text())
    margins = contract["downstream"]["engineering_threshold"]
    target = FITS / "evidence"
    with owner_lock(target, "score"):
        plans, all_curves, all_draws, people, confusions, errors, cases, references = [], [], [], [], [], [], [], []
        for parent in parents:
            parent_refs, parent_cases, case_ids = retained_controls(parent, support)
            references.append(parent_refs)
            cases.append(parent_cases.assign(arm="legacy", output="reference", seed=parent_cases.reference_seed))
            for job in discover_jobs(parent, requested_arms):
                register, curves, draws, scores = register_fit(*job)
                parent, role, arm, seed, scope = job
                plans.append(register)
                tags = dict(parent=parent, role=role, arm=arm, seed=seed)
                if curves is not None:
                    all_curves.append(curves.assign(**tags, fit_scope=scope))
                    all_draws.append(draws.assign(**tags, fit_scope=scope))
                if scores is not None:
                    if set(scores.task) != set(TASKS):
                        raise ValueError(f"replay task set differs: {job}")
                    for task in TASKS:
                        outputs = validation_probabilities(scores.loc[scores.task.eq(task)], task)
                        expected = support.loc[support.task.eq(task)]
                        errors.append(decision_errors(outputs, task).assign(**tags))
                        cases.append(outputs.merge(case_ids, on=["id", "task"], validate="many_to_one").assign(**tags))
                        for out in OUTPUTS:
                            metrics, confusion = score_variant(outputs.loc[outputs.output.eq(out)], expected, task)
                            people.append(metrics.assign(**tags, task=task, output=out))
                            confusions.append(confusion.assign(**tags, task=task, output=out))
        if not plans:
            raise ValueError("no v4 fit receipts or in-progress jobs in requested scope")
        if "original" in parents and not requested_arms:
            plans.extend(register_pretraining())
            plans.extend(register_extensions())
        registry = pd.DataFrame(plans)
        save_csv(target / "experiment_register.csv", registry)
        if all_curves:
            curves = pd.concat(all_curves, ignore_index=True)
            draws = pd.concat(all_draws, ignore_index=True)
            save_csv(target / "learning_people.csv", curves)
            save_csv(target / "draw_exposure.csv", draws)
            save_csv(target / "draw_match.csv", draw_match(draws, registry))
            plot_curves(target / "learning_curves.png", curves)
        if not people:
            raise ValueError(f"no completed validation replays; fit register saved under {target}")
        people = pd.concat(people, ignore_index=True)
        controls = pd.concat(references, ignore_index=True)
        selected_path = FITS / "selection.json"
        selected = read_json(selected_path)["selected"] if selected_path.exists() else None
        contrasts, effects = comparisons(people, controls, selected, margins)
        group = ["parent", "role", "arm", "seed", "task", "output"]
        means = people.groupby(group, as_index=False).agg(
            people=("subject", "size"), events=("events", "sum"), **{m: (m, "mean") for m in METRICS})
        scores_by_fit = means.loc[means.output.eq("fused")].pivot(
            index=["parent", "role", "arm", "seed"], columns="task", values=["people", "events", *METRICS])
        scores_by_fit.columns = [f"{task}_{metric}" for metric, task in scores_by_fit.columns]
        scores_by_fit = scores_by_fit.reset_index().assign(family="supervised", scope="complete")
        registry = (registry.set_index(["parent", "role", "arm", "seed", "family", "scope"])
                    .combine_first(scores_by_fit.set_index(["parent", "role", "arm", "seed", "family", "scope"]))
                    .reset_index())
        save_csv(target / "experiment_register.csv", registry)
        for name, values in dict(people=people, scores=means, retained_people=controls,
                                 paired_people=contrasts, contrasts=effects,
                                 declined_people=contrasts.loc[contrasts.declined_ba],
                                 confusion=pd.concat(confusions), head_errors=pd.concat(errors),
                                 fixed_case_predictions=pd.concat(cases)).items():
            save_csv(target / f"{name}.csv", values)
        same_id = effects.loc[effects.reference.str.startswith("legacy/hard_id_")]
        strongest = (same_id.sort_values(["ba_reference", "reference"], ascending=[False, True])
                     .drop_duplicates(["parent", "role", "arm", "seed", "task"]))
        save_csv(target / "strongest_same_id_observed.csv", strongest)
        save_json(target / "summary.json", dict(status="completed", selected_training_arm=selected,
            parents=list(parents), requested_arms=list(requested_arms), jobs=len(registry),
            fit_status=registry.fit_status.value_counts().to_dict(),
            score_status=registry.score_status.value_counts().to_dict(), engineering_threshold=margins,
            person_bootstrap=dict(interval=.95, replicates=2000, seed=61202, multiplicity_adjusted=False),
            split="public_validation", evidence_scope="reused MA/WG development people",
            scores=means.to_dict("records"), strongest_same_id_observed=json.loads(strongest.to_json(orient="records"))))
        print(means.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "select-b", "summarize"))
    parser.add_argument("--arm", action="append", default=[])
    parser.add_argument("--parent", action="append", default=[], choices=PARENTS)
    opts = parser.parse_args()
    if opts.stage == "summarize":
        summarize(opts.parent or PARENTS, opts.arm)
    else:
        selection(opts.stage, opts.arm)


if __name__ == "__main__":
    main()
