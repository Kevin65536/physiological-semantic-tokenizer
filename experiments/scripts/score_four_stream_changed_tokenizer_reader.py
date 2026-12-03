"""Score the full-reader refits on the selected changed-tokenizer pair."""

from itertools import product
from pathlib import Path
import time

import pandas as pd
import yaml

import train_four_stream_changed_tokenizer_reader as chosen
from experiments.scripts.score_four_stream_joint_adjudication import task_pairs
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256


full = chosen.full
OUT, RUN = chosen.OUT, chosen.RUN


def references(cfg, selection, support):
    frames = []
    prior = RUN / "full_reader_ba_budget" / "predictions.csv.gz"
    retained = pd.read_csv(prior).query("group == 'a1' and scope == 'people'")
    old = retained.loc[retained.budget.eq("ba_selected") & retained.method.isin(full.ARMS)].copy()
    old["method"] = "original__"+old.method
    frames.append(old)
    declared = cfg["references"]["retained"]
    fixed = retained.loc[retained.reader_seed.eq(0) & retained.method.isin(declared)].copy()
    fixed = fixed.drop_duplicates(["task", "method", "id"])
    if set(fixed.method) != set(declared):
        from_original = full.references(full.read_config(full.DEFAULT)[0], support)
        existing = set(fixed.method)
        missing = from_original.loc[from_original.method.isin(set(declared)-existing)]
        fixed = pd.concat([fixed, missing], ignore_index=True)
    frames.append(fixed)
    manifest = {"A3_predictions": file_sha256(prior)}
    for task in chosen.TASKS:
        path = RUN / selection["root"] / "evaluation" / task / "task_predictions.csv.gz"
        if file_sha256(path) != selection["owners"][task]["task_predictions.csv.gz"]:
            raise ValueError("the trained full-ID reference changed")
        source = pd.read_csv(path).query("scope == 'people'")
        for role in chosen.LABELS:
            prefix = selection[role]
            rows = source.loc[source.method.isin([f"{prefix}_{suffix}" for suffix in
                                ("fusion__full", "eeg__full", "hb__full", "late")])].copy()
            rows["method"] = rows.method.str.replace(prefix+"_", role+"_", n=1, regex=False)
            frames.append(rows.assign(reader_seed=0, score_origin="matched_ordered_hard_id"))
        manifest[task] = file_sha256(path)
    return pd.concat(frames, ignore_index=True), manifest


def predictions(cfg, fits):
    _, old = full.read_config(full.DEFAULT)
    results, learn, training, model_receipts = [], [], [], {}
    for fit in fits["fits"]:
        role, task, arm, seed, fold = fit["job"]
        path = Path(fit["path"])
        done = chosen.read(path/"done.json")
        label = f"{role}__{arm}"
        train = pd.read_csv(path/"training.csv")
        if done["status"] != "completed" or done["epoch"] != cfg["training"]["epochs"] or min(done["update_l2"].values()) <= 0:
            raise ValueError("a full reader did not complete the frozen task fit")
        training.append(train.assign(task=task, role=role, arm=arm, seed=seed, fold=fold))
        if fold >= 0:
            learn.append(pd.read_csv(path/"learning_people.csv").assign(task=task, arm=label, seed=seed, fold=fold))
            continue
        panel = chosen.PANELS[role][1]
        state = full.load_local_fit(path/"checkpoint.pt")
        if state["identity"] != done["identity"] or state["identity"]["panel"] != panel[-1]:
            raise ValueError("terminal head and actual changed-tokenizer surface differ")
        model, _ = full.model_for(old, task, arm, seed)
        full.restore_trainable(model, state["model"])
        events = panel[0].loc[panel[0].split.eq("validation") & panel[0].task.eq(task)]
        scores = full.predict(model, panel, events, full.read_config(full.DEFAULT)[0]["training"]["batch"])
        results.append(full.predictions(scores, events, task, label, seed))
        model_receipts[f"{task}:{label}:{seed}"] = dict(checkpoint_sha256=file_sha256(path/"checkpoint.pt"),
            tokenizer_sha256=panel[-1]["tokenizer_sha256"], active_parameters=done["parameters"],
            first_gradient_l2=done["first_gradient_l2"], update_l2=done["update_l2"], fit_draws=done["fit_draws"])
    train = pd.concat(training, ignore_index=True)
    unequal = train.groupby(["task", "arm", "seed", "fold", "epoch"]).draws.agg(["size", "nunique"])
    if not (unequal["size"].eq(2) & unequal["nunique"].eq(1)).all():
        raise ValueError("controlled reader arms did not use matched exposures")
    return pd.concat(results, ignore_index=True), pd.concat(learn, ignore_index=True), train, model_receipts


def comparisons(merged, support, cfg, margins):
    paired, passing = [], {}
    tested = (*cfg["references"]["retained"], *cfg["references"]["changed"])
    for task in chosen.TASKS:
        expected = support.loc[support.task.eq(task)]
        frame = merged.loc[merged.task.eq(task)]
        for role in chosen.LABELS:
            for seed, arm in product(cfg["reader_seeds"], full.ARMS):
                method = f"{role}__{arm}"
                source = [(method, seed, ref, 0) for ref in tested]
                source.append((method, seed, "original__"+arm, seed))
                if role == "candidate":
                    source.append((method, seed, "control__"+arm, seed))
                paired.extend(task_pairs("A5", frame, expected, source, margins))
    people = pd.concat([p for p, _ in paired], ignore_index=True)
    effects = pd.DataFrame([d for _, d in paired])
    for arm in full.ARMS:
        selected = effects.loc[effects.method.eq(f"candidate__{arm}")]
        passing[arm] = full.downstream.passing_tasks(selected, chosen.TASKS)
    return people, effects, passing


def factorial(merged, support, cfg):
    differences = []
    for task, role, seed in product(chosen.TASKS, chosen.LABELS, cfg["reader_seeds"]):
        required = support.loc[support.task.eq(task)]
        selected = merged.loc[merged.task.eq(task) & merged.reader_seed.eq(seed)]
        by_arm = {arm: full.downstream.event_scores(selected.loc[selected.method.eq(f"{role}__{arm}")], required, task)
                  for arm in full.ARMS}
        for contrast, weights in full.FACTORIAL.items():
            delta = sum(by_arm[arm][["ba", "macro_f1"]] * weight for arm, weight in weights.items())
            frame = next(iter(by_arm.values()))[["events"]].join(delta.add_prefix("delta_")).reset_index()
            differences.append(frame.assign(task=task, role=role, seed=seed, contrast=contrast))
    return pd.concat(differences, ignore_index=True)


def run():
    started = time.monotonic()
    cfg, _ = chosen.contract()
    rule = chosen.selection(cfg)
    with owner_lock(OUT, "score"):
        if (OUT/"summary.json").exists():
            raise FileExistsError("retained completed A5 result")
        chosen.prepare(rule)
        completed = chosen.read(OUT/"fits/completion.json")
        if completed["status"] != "completed" or len(completed["fits"]) != len(chosen.jobs(cfg, False)):
            raise ValueError("all prespecified reader fits must complete before development scoring")
        merged, curves, training, identities = predictions(cfg, completed)
        support = full.downstream.validation_support(chosen.PANELS["candidate"][1][0])
        controls, references_hashes = references(cfg, rule, support)
        merged = pd.concat([merged, controls], ignore_index=True)
        previous = yaml.safe_load(full.downstream.CONFIG.read_text())
        people, effects, passing = comparisons(merged, support, cfg, previous["downstream"]["engineering_threshold"])
        factorial_people = factorial(merged, support, cfg)
        fit_curve = curves.groupby(["task", "arm", "seed", "scope", "epoch"], as_index=False)[["ba", "nll"]].mean()
        held = fit_curve.query("scope == 'held_training_person'").groupby(["task", "epoch"], as_index=False)[["ba", "nll"]].mean()
        for name, data in dict(predictions=merged, task_paired_people=people, task_contrasts=effects,
                               factorial_people=factorial_people, inner_learning_people=curves,
                               learning_curves=fit_curve, full_training=training).items():
            full.csv_atomic(data, OUT/f"{name}.{'csv.gz' if name == 'predictions' else 'csv'}")
        base, _ = full.read_config(full.DEFAULT)
        visual = ("candidate__pretrained_cross", "control__pretrained_cross", "candidate__fresh_no_cross", "control__fresh_no_cross")
        full.plot_curves(OUT, {task: {"selected_epoch": 8} for task in chosen.TASKS}, arms=visual)
        full.plot_cases(merged, base, OUT, arms=visual, primary_arm=visual[0],
                        references=(("raw_ordered", "Raw"), ("candidate_fusion__full", "Matched ID")))
        physical = {}
        for task in chosen.TASKS:
            source = chosen.read(RUN/rule["root"]/"evaluation"/task/"summary.json")
            guard_field = "guards" if rule["selected"] == "D4" else "waveform_and_code_guards"
            physical[task] = dict(guard=source[guard_field][rule["candidate"]], source_sha256=rule["owners"][task]["summary.json"],
                                  attribute_pairs=source["attribute_pairs"])
        full.json_atomic(OUT/"summary.json", dict(status="completed", experiment_id=cfg["experiment_id"],
            selected=rule, original_reader_weight_transfer=True, fresh_readers_from_scratch=True,
            full_fit_identities=identities, strong_task_passes=passing,
            joint_endpoint_satisfied=False, physical=physical,
            Hb_preservation_identity=file_sha256(RUN/"joint_adjudication_c4_v2/summary.json"),
            final_epochs=cfg["training"]["epochs"], held_training_curves=held.to_dict("records"),
            fit_cpu_seconds=completed["cpu_seconds"], fit_seconds=completed["elapsed_seconds"], fit_draws=completed["draws"],
            ref_digests=references_hashes, score_implementation_sha256=file_sha256(__file__), scoring_seconds=time.monotonic()-started,
            population="Repeated public development. Exactly the retained 4 MA and 5 WG people. New task training seeds are correlated sensitivity checks."))


if __name__ == "__main__":
    run()
