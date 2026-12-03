"""Verify train-only evidence for the single public-development replay and stage its run order."""

import argparse
from itertools import product
import json
from pathlib import Path
import shlex
import subprocess

import fit_four_stream_constrained_theta_deployment as constrained_deployment
import score_four_stream_shared_theta_deployment as shared
import score_four_stream_theta_assignment_full as assignment
import score_four_stream_theta_constrained_public_pulse as constrained_pulse
import score_four_stream_theta_constrained_train as constrained
import score_four_stream_theta_public_pulse as pulse
import score_four_stream_theta_shared_teacher_pairing_public as pairing
import score_four_stream_strong_oof as strong
from src.utils.io import file_sha256
from train_fixed_span_reader import PARENT


ROOT, RUN, evaluation = shared.ROOT, shared.RUN, shared.evaluation
TRAINER = shared.trainer
STAGING = RUN / "operations" / "final_confirmation_staging"
RELEASE = RUN / "final_freeze.json"
SELECTION = RUN / "operations" / "joint_candidate_preconfirmation.json"
PARENTS, SEEDS = ("original", "independent"), (1201, 1217)
CELLS = tuple(product(PARENTS, SEEDS))
GRIDS = ("theta", "nearest", "matched", "shuffled", "historical")
SECONDARY = ("constrained", "rotated_constrained")
SCRIPTS = Path("experiments/scripts")


def read(path):
    return evaluation.prior.read_json(path)


def theta_name(parent, seed, grid, mode="learned"):
    stem = f"shared_theta_{parent}_{seed}_{grid}"
    return stem if mode == "learned" else f"{stem}_{mode}"


def training_inputs(parent):
    base = assignment.assignment.training_panel(parent)
    assets = {grid: assignment.load_full_assignment_panel(base, parent, grid)[-1]
              for grid in GRIDS if grid != "historical"}
    return {"historical": base[-1], **assets}


def secondary_inputs(parent):
    base = assignment.assignment.training_panel(parent)
    return {arm: constrained.load_full_constrained_panel(base, parent, arm)[-1] for arm in SECONDARY}


def bind_theta(parent, seed, grid, mode, inputs):
    row = shared.public_binding(parent, seed, grid, mode)
    if row["input_code_identity"] != inputs[grid]:
        raise ValueError(f"shared theta and ordinary reader use different signed train grids for {grid}")
    return {"name": theta_name(parent, seed, grid, mode), **row}


def bind_ordinary(parent, seed, width, identity, ledger):
    arm = f"historical_baseline{width}"
    slug = f"historical_{parent}_{width}d_{seed}"
    path = evaluation.named_artifact(RUN, "calibration", slug)
    job = dict(parent=parent, seed=seed, width=width, arm=arm, epoch=8,
               training_fit=shared.complete_proof(parent, seed, "historical", width),
               calibration=slug, calibration_sha256=file_sha256(path), calibrate_tasks=list(evaluation.TASKS))
    path = ROOT / job["training_fit"]["training_fit"]
    if parent == "independent" and seed == 1217:
        fit = read(path)
    else:
        prior = evaluation.prior
        fit = prior.fit_receipt(path.parent, parent, "candidate", {8: "baseline", 32: "wide"}[width], seed, "complete")
        replay = read(path.with_name("scores.json"))
        recorded = read(prior.RUN / "summary.json")["complete_shared_reader_checkpoint_sha256"]
        if (replay["status"] != "completed" or replay["identity"] != fit["identity"]
                or replay["checkpoint_sha256"] != fit["checkpoint_sha256"]
                or recorded[str(path.parent.relative_to(prior.RUN))] != fit["checkpoint_sha256"]):
            raise ValueError(f"historical {width}D score receipt does not match the restored weights")
        available(path.with_name("predictions.csv.gz"))
    panel = fit["identity"]["panel"]
    if any(panel[key] != identity[key] for key in ("tokenizer_sha256", "dictionaries", "task_hard_ids")):
        raise ValueError(f"historical {width}D checkpoint is bound to different tokenizer or codebooks")
    temperatures, _ = evaluation.calibration_temperatures(RUN, job, ledger, {"identity": {"panel": identity}})
    if any(not evaluation.TEMPERATURE_RANGE[0] <= value <= evaluation.TEMPERATURE_RANGE[1] for value in temperatures.values()):
        raise ValueError("historical reader calibration scale is outside the frozen bounds")
    return job


def available(path):
    if not path.is_file():
        raise FileNotFoundError(path)


def bind_ordered(inputs, ledger):
    relative = "strong_references/calibration.json"
    path = RUN / relative
    fit = read(path)
    _, readout_path, _ = strong.contract()
    if (fit["status"] != "completed" or fit["scope"] != evaluation.TRAIN_ONLY or fit["ledger_sha256"] != ledger
            or fit["readout_config_sha256"] != file_sha256(readout_path)
            or fit["controls_implementation_sha256"] != file_sha256(strong.capacity.__file__)
            or set(fit["raw"]) != set(evaluation.TASKS) or set(fit["exact_r10"]) != set(PARENTS)):
        raise ValueError("ordered classifier temperatures do not bind the signed training-only readout")
    retained = evaluation.prior.RETAINED
    verification = read(retained / "verification.json")
    if verification["status"] != "completed":
        raise ValueError("the historical raw reference is missing its signed receipt")
    available(retained / "original" / "case_predictions.csv")
    for raw in fit["raw"].values():
        available(ROOT / raw["fits"]["historical_prediction_path"])
    for parent, receipt in fit["exact_r10"].items():
        origin = "joint_alpha" if parent == "original" else "joint_alpha_independent_parent"
        for task in evaluation.TASKS:
            available(retained.parent / origin / "evaluation" / task / "task_predictions.csv.gz")
        available(retained / parent / "predictions.csv.gz")
        available(retained / parent / "tokenizer_inputs.json")
        grids = {grid: identity for grid, identity in inputs[parent].items() if grid != "historical"}
        policy = receipt["policy"]
        if (set(receipt["fits"]) != set(grids) or set(receipt["source_folds"]) != {"0", "1", "2"}
                or any(set(scales) != set(evaluation.TASKS) for scales in receipt["fits"].values())
                or any(identity["assignment_receipt_sha256"] != policy["full_train_release_sha256"]
                       or identity["task_hard_ids"] != policy["full_train_grids"][grid]
                       or identity["dictionaries"] != policy["dictionaries"]
                       for grid, identity in grids.items())):
            raise ValueError(f"ordered comparison scales do not correspond to the four exact {parent} grids")
    return dict(path=relative, sha256=file_sha256(path))


def bind_ordered_secondary(inputs, ledger, primary):
    relative = "strong_references/calibration_r12.json"
    path = RUN / relative
    fit = read(path)
    _, readout_path, _ = strong.contract()
    if (fit["status"] != "completed" or fit["scope"] != evaluation.TRAIN_ONLY or fit["ledger_sha256"] != ledger
            or fit["shared_raw_calibration_sha256"] != primary["sha256"]
            or fit["readout_config_sha256"] != file_sha256(readout_path)
            or fit["controls_implementation_sha256"] != file_sha256(strong.capacity.__file__)
            or set(fit["exact_r12"]) != set(PARENTS)):
        raise ValueError("R12 ordered scales must be fitted on the signed training ledger")
    for parent, reference in fit["exact_r12"].items():
        root, arms = evaluation.assignment_reference_source(RUN, parent, "r12")
        _, policy = evaluation.assignment_ridge_policy(RUN, root, parent, arms, "r12")
        if (reference["policy"] != policy or set(reference["fits"]) != set(arms)
                or set(reference["source_folds"]) != {"0", "1", "2"}
                or any(set(scales) != set(evaluation.TASKS) for scales in reference["fits"].values())
                or any(identity["task_hard_ids"] != policy["full_train_grids"][grid]
                       for grid, identity in inputs[parent].items())):
            raise ValueError(f"R12 proper-score baselines require the same verified grids for {parent}")
    return dict(path=relative, sha256=file_sha256(path))


def stage():
    selection = read(SELECTION)
    if selection["status"] != "registered_before_development" or "R10 directed" not in selection["primary"]:
        raise ValueError("stage the registered R10 shared-teacher primary")
    ledger = file_sha256(PARENT / "events.csv")
    unresolved = []

    def verify(label, function, *args):
        try:
            return function(*args)
        except (AssertionError, FileNotFoundError, ValueError) as error:
            unresolved.append(dict(binding=label, reason=str(error)))
            return None

    native_archive = assignment.assignment.FIXED.PANEL_DIR / "validation.npz"
    verify("fixed public-development native archive availability", available, native_archive)
    inputs = {parent: verify(f"{parent}: train grids", training_inputs, parent) for parent in PARENTS}
    theta_jobs, ordinary_jobs, pairing_jobs, pulse_jobs = [], [], [], []
    primary = [theta_name(parent, seed, "theta") for parent, seed in CELLS]
    for parent, seed in CELLS:
        if inputs[parent] is None:
            continue
        models = [(grid, "learned") for grid in GRIDS]
        models.extend(("theta", mode) for mode in shared.MODES if mode != "learned")
        for grid, mode in models:
            name = theta_name(parent, seed, grid, mode)
            job = verify(name, bind_theta, parent, seed, grid, mode, inputs[parent])
            if job is not None:
                theta_jobs.append(job)
        for width in (8, 32):
            ref = verify(f"{parent} {seed} {width}D", bind_ordinary, parent, seed, width, inputs[parent]["historical"], ledger)
            if ref is not None:
                ordinary_jobs.append(ref)

    ready_jobs = {row["name"] for row in theta_jobs}
    for parent in PARENTS:
        cells = [[theta_name(parent, seed, grid) for grid in pulse.GRIDS] for seed in SEEDS]
        name = f"shared_theta_pulse_{parent}"
        if all(item in ready_jobs for cell in cells for item in cell):
            job = verify(name, pulse.binding, name, cells)
            if job is not None:
                pulse_jobs.append(job)

    ordered = verify("ordered raw and exact-grid comparators", bind_ordered, inputs, ledger) if all(inputs.values()) else None
    selection_secondary = verify("R12 signed selection contrasts", constrained_deployment.admission)
    inputs_secondary = {parent: verify(f"{parent}: R12 train grids", secondary_inputs, parent) for parent in PARENTS}
    if selection_secondary is not None:
        for parent, seed in CELLS:
            if inputs_secondary[parent] is None:
                continue
            for grid in SECONDARY:
                job = verify(theta_name(parent, seed, grid), bind_theta, parent, seed, grid, "learned", inputs_secondary[parent])
                if job is not None:
                    theta_jobs.append(job)
    ordered_secondary = (verify("R12 exact-grid ordered comparators", bind_ordered_secondary, inputs_secondary, ledger, ordered)
                         if ordered and all(inputs_secondary.values()) else None)
    secondary = [theta_name(parent, seed, "constrained") for parent, seed in CELLS]
    rotated = [theta_name(parent, seed, "rotated_constrained") for parent, seed in CELLS]
    pulse_secondary = []
    ready_jobs = {row["name"] for row in theta_jobs}
    for seed, grid in product(SEEDS, ("theta", "constrained")):
        target = theta_name("original", seed, grid)
        stem = f"shared_theta_source_pairing_original_{seed}"
        name = stem if grid == "theta" else f"{stem}_{grid}"
        if target in ready_jobs:
            job = verify(name, pairing.public_binding, name, target, seed, grid)
            if job is not None:
                pairing_jobs.append(job)
    for parent in PARENTS:
        cells = [[theta_name(parent, seed, grid) for grid in (*SECONDARY, "theta")] for seed in SEEDS]
        if all(item in ready_jobs for cell in cells for item in cell):
            name = f"shared_theta_constrained_pulse_{parent}"
            job = verify(name, constrained_pulse.binding, name, f"shared_theta_pulse_{parent}", cells)
            if job is not None:
                pulse_secondary.append(job)
    if not unresolved and (len(theta_jobs), len(ordinary_jobs), len(pairing_jobs), len(pulse_jobs), len(pulse_secondary)) != (36, 8, 4, 2, 2):
        raise ValueError("final replay coverage does not include both seeded cells and their matched controls")
    sources = (Path(__file__), Path(evaluation.__file__), Path(constrained_deployment.__file__),
               ROOT / SCRIPTS / "plot_four_stream_physical_readout.py")
    return dict(
        status="unresolved" if unresolved else "ready", schema="four_stream_final_confirmation_v5",
        scope=dict(fit_splits=["train"], replay_splits=["validation"], test="forbidden", protected="forbidden"),
        selection=dict(path=str(SELECTION.relative_to(RUN)), sha256=file_sha256(SELECTION), secondary=selection_secondary),
        trainer_sha256=file_sha256(TRAINER.__file__), base_config_sha256=file_sha256(TRAINER.CONFIG),
        sources={str(path.relative_to(ROOT)): file_sha256(path) for path in sources},
        public_display=dict(source="theta_shared_deployment", candidate="shared_theta", theta_jobs=primary,
                            secondary_theta_jobs=secondary, rotated_theta_jobs=rotated),
        theta_jobs=theta_jobs, ordinary_reference_jobs=ordinary_jobs, ordered_calibration=ordered,
        ordered_calibration_r12=ordered_secondary, theta_source_pairing_jobs=pairing_jobs, theta_pulse_jobs=pulse_jobs,
        theta_constrained_pulse_jobs=pulse_secondary, unresolved=unresolved,
    )


def replay_commands(plan):
    def script(owner, *args):
        return [".venv/bin/python", str(SCRIPTS / owner), *args]

    for row in plan["theta_jobs"]:
        yield (row["parent"], script(Path(shared.__file__).name, "replay", "--job", row["name"], "--device", "cuda"),
               shared.OUT / row["name"] / "summary.json")
    for row in plan["theta_source_pairing_jobs"]:
        yield (row["parent"], script(Path(pairing.__file__).name, "score", "--name", row["name"], "--device", "cuda"),
               pairing.public_folder(row["grid"]) / row["name"] / "summary.json")
    for row in plan["theta_pulse_jobs"]:
        yield (row["name"].removeprefix("shared_theta_pulse_"),
               script(Path(pulse.__file__).name, "score", "--job", row["name"], "--device", "cuda"),
               pulse.OUT / row["name"] / "summary.json")
    for row in plan["theta_constrained_pulse_jobs"]:
        yield (row["name"].removeprefix("shared_theta_constrained_pulse_"),
               script(Path(constrained_pulse.__file__).name, "score", "--job", row["name"], "--device", "cuda"),
               constrained_pulse.OUT / row["name"] / "summary.json")
    for grid in ("theta", "constrained"):
        if any(row["grid"] == grid for row in plan["theta_source_pairing_jobs"]):
            yield ("summaries", script(Path(pairing.__file__).name, "assess", "--grid", grid),
                   pairing.public_folder(grid) / "evidence" / "summary.json")
    yield "summaries", script("plot_four_stream_physical_readout.py", "--confirmation"), None


def staged_outputs(plan):
    location = shlex.quote(str(STAGING.relative_to(ROOT) / "plan.json"))
    release = shlex.quote(str(RELEASE.relative_to(ROOT)))
    validator = shlex.quote(str(Path(__file__).relative_to(ROOT)))
    header = ["#!/usr/bin/env bash", "set -euo pipefail", f"cd {shlex.quote(str(ROOT))}", "export PYTHONPATH=.",
              f"cmp {location} {release}", f"exec .venv/bin/python {validator} --replay \"$@\""]
    return {"plan.json": json.dumps(plan, indent=2, sort_keys=True) + "\n",
            "replay.sh": "\n".join([*header, "", *(f"# [{lane}] {shlex.join(command)}"
                                                   for lane, command, _ in replay_commands(plan))]) + "\n"}


def verify_result(receipt, digest):
    record = read(receipt)
    if (record["status"] != "completed" or record["final_freeze_sha256"] != digest
            or not record["files"] or any(file_sha256(receipt.parent / name) != sha for name, sha in record["files"].items())):
        raise ValueError(f"retained public result differs from the existing signed plan: {receipt}")


def replay(plan, lane):
    if plan["status"] != "ready" or (STAGING / "plan.json").read_bytes() != RELEASE.read_bytes():
        raise ValueError("public replay requires the existing exact signed plan from the single final freeze")
    digest = file_sha256(RELEASE)
    for owner, command, receipt in replay_commands(plan):
        if lane in PARENTS and lane != owner:
            continue
        if receipt is not None and receipt.is_file():
            verify_result(receipt, digest)
            print(f"Verified existing public result {receipt}", flush=True)
            continue
        if lane == "summaries" and owner != lane:
            raise FileNotFoundError(f"complete the {owner} public replay before combining evidence: {receipt}")
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        if receipt is not None:
            verify_result(receipt, digest)


def launch(plan, devices):
    if plan["status"] != "ready" or (STAGING / "plan.json").read_bytes() != RELEASE.read_bytes():
        raise ValueError("public replay launch requires the exact existing single final freeze")
    digest = file_sha256(RELEASE)[:12]
    if len(set(devices)) != len(PARENTS) or any(not (cid.isdecimal() or cid.startswith("GPU-")) for cid in devices):
        raise ValueError("assign one distinct selected CUDA device to each parent")
    for parent, cid in zip(PARENTS, devices, strict=True):
        unit = f"four-dynamics-confirm-{digest}-{parent}"
        log = STAGING / f"{parent}.log"
        command = ["systemd-run", "--user", "--service-type=exec", f"--unit={unit}",
                   f"--working-directory={ROOT}", f"--property=StandardOutput=append:{log}",
                   "--property=StandardError=inherit", f"--setenv=CUDA_VISIBLE_DEVICES={cid}",
                   "--setenv=OMP_NUM_THREADS=4", "--setenv=OPENBLAS_NUM_THREADS=4", "--setenv=MKL_NUM_THREADS=4",
                   "bash", str(STAGING / "replay.sh"), "--lane", parent]
        state = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True, check=False)
        active = state.stdout.strip()
        if active in {"active", "activating"}:
            print(f"Existing active replay {unit}", flush=True)
        elif active == "failed":
            subprocess.run(["systemctl", "--user", "start", unit], cwd=ROOT, check=True)
        else:
            subprocess.run(command, cwd=ROOT, check=True)
        subprocess.run(["systemctl", "--user", "show", unit, "--property=ActiveState,SubState,MainPID,Result"],
                       cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--check", action="store_true")
    operation.add_argument("--replay", action="store_true")
    operation.add_argument("--launch", nargs=2, metavar=("ORIGINAL_GPU", "INDEPENDENT_GPU"))
    parser.add_argument("--require-ready", action="store_true")
    parser.add_argument("--lane", choices=(*PARENTS, "summaries"))
    args = parser.parse_args()
    if (args.replay or args.launch) and not RELEASE.is_file():
        parser.error(f"public replay requires the existing single final freeze at {RELEASE}")
    if args.lane and not args.replay:
        parser.error("a replay lane requires --replay")
    plan = stage()
    for name, content in staged_outputs(plan).items():
        path = STAGING / name
        if args.replay or args.launch or args.check:
            if path.read_text() != content:
                raise ValueError(f"the staged public replay plan is stale: {path}")
        else:
            STAGING.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(path.suffix + ".tmp")
            pending.write_text(content)
            pending.replace(path)
    print(f"{plan['status']}: {STAGING / 'plan.json'}", flush=True)
    for missing in plan["unresolved"]:
        print(f"{missing['binding']}: {missing['reason']}", flush=True)
    if args.replay:
        replay(plan, args.lane)
    if args.launch:
        launch(plan, args.launch)
    if args.require_ready and plan["status"] != "ready":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
