"""Repeat the shared theta residual on the second verified corrected-independent reader."""

import argparse

import numpy as np
import pandas as pd
import torch
import yaml

import fit_four_stream_assignment_oof as nominal
import fit_four_stream_shared_theta_deployment as deploy
import score_four_stream_theta_shared_teacher as shared
from run_dual_component_tokenizer import owner_lock
from src.utils.io import file_sha256

r10, TASK, rank, trainer = shared.r10, shared.TASK, shared.rank, shared.trainer
OUT, BUNDLE = shared.OUT / "independent_repeat", deploy.OUT / "independent_1217"
CONFIG = shared.CONFIG.with_name("four_stream_theta_shared_teacher_independent_repeat_v1.yaml")
PARENT, SEED = "independent", 1217


def contract():
    cfg = yaml.safe_load(CONFIG.read_text())
    registered = shared.contract()
    old, _, _, _, _, _, oof, grid, historical, _ = nominal.contract(PARENT, repeat=True)
    if (trainer.ROOT / cfg["output"] != OUT or trainer.ROOT / cfg["calibrated_bundle"] != BUNDLE
            or cfg["scope"] != registered["scope"] or cfg["scope"] != old["scope"]
            or cfg["parent"] != PARENT or cfg["seed"] != SEED or old["reader_seeds"] != [SEED]):
        raise ValueError("the second corrected independent fit must match the same reader and scope")
    return cfg | registered, oof, grid, historical, old


def checkpoint(fold, device, scope):
    root = shared.OUT / PARENT / "fit" / f"fold_{fold}"
    source = root / "summary.json"
    proof = trainer.decision.a5.read(source)
    state = root / "shared_teacher.pt"
    if (proof["status"] != "completed" or proof["parent"] != PARENT or proof["pilot"] or proof["scope"] != scope
            or proof["fold"] != fold or proof["seeds"] != [1201] or proof["config_sha256"] != file_sha256(shared.CONFIG)
            or file_sha256(state) != proof["files"][state.name] or file_sha256(root / "people.csv") != proof["files"]["people.csv"]):
        raise ValueError("the standalone teacher is not from the matched prior fitting cohort")
    return torch.load(state, weights_only=True, map_location=device), source


def historical_heads(archive, panel, outer, runtime, cfg, fold):
    root = archive / f"seed_{SEED}" / f"fold_{fold}"
    proof = trainer.decision.a5.read(root / "summary.json")
    raw = root / "calibration_oof.csv.gz"
    if (proof["status"] != "completed" or proof["parent"] != PARENT or proof["scope"] != cfg["scope"]
            or proof["tokenizer"] != panel[-1] or proof["epoch"] != r10.EPOCH or proof["seed"] != SEED
            or proof["fold"] != fold or proof["files"][raw.name] != file_sha256(raw)):
        raise ValueError("historical repeat OOF is not the new corrected independent reader")
    held = pd.read_csv(raw, dtype={"subject": str, "id": str})
    held["component"] = held.component.str.removeprefix("historical_")
    fit_group, held_group = zip(*trainer.full.person_folds(outer[TASK][0], cfg["inner_folds"]), strict=True)
    offsets, cohorts = shared.r8.exact_oof(proof, held, fit_group, held_group, TASK)
    refs, results, native = {}, {}, {}
    phases = {}
    for width, name in ((8, "baseline"), (32, "baseline32")):
        signed = proof["outer_readers"][name]
        local = trainer.ROOT / signed["receipt"]
        phases[width] = trainer.get_receipt(local.parent)["identity"]["phase_config"]
    base = {"parent": PARENT, "epochs": r10.EPOCH, "arm_contracts": phases}
    for width, name in ((8, "baseline"), (32, "baseline32")):
        results[width], _, refs[width] = rank.outer_reader(panel, runtime, outer, fold, base, "historical_baseline",
                                                         width, SEED)
        signed = proof["outer_readers"][name]
        if (signed["checkpoint_sha256"] != refs[width]["checkpoint_sha256"]
                or signed["fit_sha256"] != refs[width]["receipt_sha256"]):
            raise ValueError("historical reference reader changed from the exact paired calibration")
        native[width] = proof["temperatures"][name][TASK]["temperature"]
    return results, native, offsets, dict(calibration=cohorts, ordinary=refs, source_sha256=file_sha256(root / "summary.json"))


@torch.inference_mode()
def run(fold, device):
    cfg, nested_root, grid_root, historical, reader_cfg = contract()
    output = OUT / "fit" / f"fold_{fold}"
    with owner_lock(output):
        if (output / "summary.json").exists():
            raise FileExistsError("retain completed exact independent seed 1217 repeat")
        panel, lineage = rank.load_training_panel(r10.independent_assets)
        bands, measurement = r10.bound_training_bands(panel, PARENT)
        outer = {task: folds[fold] for task, folds in rank.each_fold(panel[0], len(cfg["outer_folds"])).items()}
        fit, held = outer[TASK]
        split = {task: trainer.full.person_folds(group, cfg["inner_folds"]) for task, (group, _) in outer.items()}
        selected, raw, nested_sha = r10.nested_reader_source(SEED, fold, reader_cfg, panel, nested_root)
        boards = {"historical": panel, **r10.emitted_panels(panel, fold, grid_root)}
        runtime = {arm: trainer.DevicePanel(board, device) for arm, board in boards.items()}
        inner_q, inner_proof = shared.inner_templates(panel, bands, split, boards, runtime, [selected], fit, grid_root,
                                                      fold, device, PARENT, cfg["teacher_C"])
        teacher, reference = checkpoint(fold, device, cfg["scope"])
        heads, heat, branch, checked = historical_heads(historical, panel, outer, runtime["historical"], cfg, fold)
        predictions, q_tables, details = [], [], {}
        train, check = zip(*split[TASK], strict=True)
        for task, (_, points) in outer.items():
            logits = heads[32][task].to(device)
            if task == TASK:
                logits = logits / heat[32]
            predictions.append(rank.event_scores(points, task, "old_calibrated32", logits.mean(1).cpu()))
        for arm in shared.GRIDS:
            if arm == "historical":
                base, margins, t = heads[8], branch, heat[8]
                source = checked
            else:
                base, source = r10.nominal_from_grid(boards[arm], runtime[arm], outer, arm, SEED, fold, selected, PARENT)
                rows = raw.loc[raw.component.eq(arm)].assign(component="baseline8")
                proof = {"calibration_readers": {"baseline": selected["calibration_readers"][arm]}}
                margins, _ = shared.r8.exact_oof(proof, rows, train, check, TASK)
                t = selected["temperatures"][arm][TASK]["temperature"]
            gamma, audit = shared.fit_scales(fit, margins, t, inner_q[arm], cfg["scale_C"])
            q = shared.hard_q(runtime[arm], held, teacher["slope"], teacher)
            comparisons = dict(zero=q["replay_mean"], unit=q["true"], learned=gamma["true"] * q["true"],
                               target_shuffled=gamma["target_shuffled"] * q["target_shuffled"],
                               time_shuffled=gamma["time_shuffled"] * q["time_shuffled"],
                               replay_order=gamma["true"] * q["replay_order"])
            for task, (_, points) in outer.items():
                raw_heads = base[task].to(device)
                posed = raw_heads / t if task == TASK else raw_heads
                for control, increment in comparisons.items():
                    estimate = r10.EEGMarginOffset.offset_heads(posed, increment) if task == TASK else posed
                    torch.testing.assert_close(estimate[:, 1], posed[:, 1], rtol=0, atol=0)
                    if task != TASK:
                        torch.testing.assert_close(estimate, posed, rtol=0, atol=0)
                    predictions.append(rank.event_scores(points, task, f"{arm}_{control}", estimate.mean(1).cpu()))
            q_tables.append(pd.DataFrame(
                {"id": held.id, "arm": arm, "raw_margin": base[TASK].mean(1).diff().flatten().cpu().numpy(),
                 **{key: q[key].cpu().numpy() for key in shared.TEACHERS}}, index=held.index,
            ))
            details[arm] = dict(reader=source, temperature=t, calibration=audit, gains=gamma)
        final = pd.concat(predictions, ignore_index=True)
        files = {"predictions.csv.gz": final, "people.csv": rank.metrics(final), "calibration_features.csv.gz": pd.concat(q_tables)}
        for name, rows in files.items():
            trainer.full.csv_atomic(rows, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", scope=cfg["scope"], parent=PARENT, seed=SEED, fold=fold, measured=measurement,
            config_sha256=file_sha256(CONFIG), implementation_sha256=file_sha256(__file__),
            exact_nested_oof_sha256=nested_sha, inner=inner_proof, prior_teacher_sha256=file_sha256(reference),
            grid=details, panel=lineage, files={name: file_sha256(output / name) for name in files},
        ))
    return output


def summarize(*, bundle=False):
    cfg, _, _, _, _ = contract()
    people, events, sources = [], [], {}
    for fold in cfg["outer_folds"]:
        output = OUT / "fit" / f"fold_{fold}"
        path = output / "summary.json"
        proof = trainer.decision.a5.read(path)
        if (proof["seed"] != SEED or proof["fold"] != fold or proof["scope"] != cfg["scope"]
                or proof["config_sha256"] != file_sha256(CONFIG)
                or any(file_sha256(output / file) != digest for file, digest in proof["files"].items())):
            raise ValueError("corrected independent seed 1217 evidence changed")
        people.append(pd.read_csv(output / "people.csv").assign(seed=SEED, fold=fold))
        events.append(pd.read_csv(output / "calibration_features.csv.gz", dtype={"id": str}))
        sources[fold] = file_sha256(path)
    if bundle:
        return fit_bundle(pd.concat(events, ignore_index=True), sources, cfg)
    evidence = OUT / "evidence"
    with owner_lock(evidence):
        if (evidence / "summary.json").exists():
            raise FileExistsError("retain exact corrected independent repeat contrasts")
        controls = ("theta_zero", "theta_unit", "theta_replay_order", "theta_target_shuffled", "theta_time_shuffled", "historical_zero",
                    "nearest_learned", "matched_learned", "shuffled_learned", "historical_learned", "old_calibrated32")
        comparisons = tuple(("theta_learned", name) for name in controls)
        summaries = rank.compare_summaries(pd.concat(people, ignore_index=True), comparisons)
        for name, values in summaries.items():
            trainer.full.csv_atomic(values, evidence / name)
        trainer.full.json_atomic(evidence / "summary.json", dict(
            status="completed", scope=cfg["scope"], sources=sources, config_sha256=file_sha256(CONFIG),
            files={name: file_sha256(evidence / name) for name in summaries},
        ))
    return evidence


def fit_bundle(events, sources, cfg):
    """Reuse the full measured teacher, adding only the new held-reader calibration."""
    previous = deploy.OUT / PARENT
    proof = trainer.decision.a5.read(previous / "summary.json")
    original = previous / "theta_head.pt"
    if (proof["scope"] != deploy.contract()[0]["scope"] or proof["status"] != "prepared_train_only"
            or proof["parent"] != PARENT or proof["theta_head_sha256"] != file_sha256(original)):
        raise ValueError("the retained independent all-train measured teacher is unavailable")
    panel = r10.assignment.training_panel(PARENT)
    points = panel[0].loc[panel[0].task.eq(TASK)]
    packed = torch.load(original, weights_only=True, map_location="cpu")
    options = {}
    used = {}
    for arm in shared.GRIDS:
        rows = events.loc[events.arm.eq(arm)].set_index("id", verify_integrity=True).loc[points.id]
        margin = rows.raw_margin
        thermal, _ = rank.fit_temperature(points, margin.to_numpy(), TASK)
        gamma, audit = shared.fit_scales(points, margin, thermal["temperature"], rows, cfg["scale_C"])
        options[arm] = dict(temperature=thermal["temperature"], gains=gamma, objective=audit, calibration=thermal)
        used[arm] = dict(features_sha256=shared.r8.DIGEST(rows[list(shared.TEACHERS)].to_numpy()),
                         nominal_raw_sha256=shared.r8.DIGEST(margin.to_numpy()))
    packed["scoring"] = {SEED: options}
    with owner_lock(BUNDLE):
        if (BUNDLE / "summary.json").exists():
            raise FileExistsError("preserve corrected seed 1217 full-train gamma")
        target = BUNDLE / "theta_head.pt"
        trainer.ordered.fixed.checkpoint(target, packed)
        trainer.full.json_atomic(BUNDLE / "summary.json", proof | dict(
            seed_grid_options=packed["scoring"], theta_head_sha256=file_sha256(target),
            repeat=dict(seed=SEED, true_fit_only_theta_receipt_sha256=file_sha256(previous / "summary.json"),
                        fit_sources=sources, q_and_nominal=used, source_sha256=file_sha256(__file__),
                        config_sha256=file_sha256(CONFIG)),
        ))
    return BUNDLE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "fit", "summarize", "bundle"))
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.stage == "synthetic":
        contract()
        shared.synthetic()
    elif a.stage == "fit":
        print(run(a.fold, a.device), flush=True)
    else:
        print(summarize(bundle=a.stage == "bundle"), flush=True)
