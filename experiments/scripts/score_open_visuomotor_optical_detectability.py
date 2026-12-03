"""Evaluate planted optical pulses on the frozen v9 measured-noise panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import yaml

import fit_open_visuomotor_optical_fir as parent
from fetch_open_cmx import atomic_json
from src.foundation import visuomotor_optical_detectability as numeric
from src.foundation import visuomotor_optical_fir as fir
from src.utils.io import file_sha256


ROOT = parent.ROOT
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_visuomotor_optical_detectability_v1.yaml"
CONFIG_SHA = "0daa426f5a3fe71c25770323b44ed1e187a0ec7e3c076bef7ffcda494d447de3"
AMPLITUDES = np.array([0., .0005, .0015, .005, .015])
PERMUTATIONS = 39
DRAWS = 40
SEED = 29603
_PANEL = None


@dataclass(frozen=True)
class WavePanel:
    base: np.ndarray
    observed: np.ndarray
    source_people: np.ndarray
    source_blocks: np.ndarray
    source_folds: tuple
    held_groups: tuple
    source_stops_at: int
    source_scale: float


@dataclass(frozen=True)
class NativeDesign:
    time: np.ndarray
    masks: tuple
    subject: str
    block: int
    display: np.ndarray
    side: np.ndarray
    height: np.ndarray


def retained_data(output, workers):
    if file_sha256(CONFIG) != CONFIG_SHA:
        raise ValueError("frozen optical detectability contract changed")
    cfg = yaml.safe_load(CONFIG.read_text())
    parent_cfg, panel, events, erp = parent.source_panel()
    previous = ROOT / parent_cfg["output"]
    files = {"summary_public.json": cfg["parent_summary_sha256"],
             "independent_verification_public.json": cfg["parent_replay_sha256"]}
    if cfg["parent_contract_sha256"] != parent.CONFIG_SHA or any(file_sha256(previous / p) != h for p, h in files.items()):
        raise ValueError("this synthetic experiment must retain the completed native FIR identity")
    old = json.loads((previous / "summary_public.json").read_text())
    checkpoint = previous / "source_optical_checkpoint_local.json"
    if (old["inherited_erp_receipt_sha256"] != erp or file_sha256(checkpoint) != old["checkpoint_sha256"]
            or json.loads(checkpoint.read_text())["implementation_sha256"] !=
            {"runner": file_sha256(parent.__file__), "foundation": file_sha256(fir.__file__)}):
        raise ValueError("the completed parent source pipeline differs from the present evidence")
    # The simulation needs the original physical support only, not ECG, eye or early ERP inputs.
    events["donor_index"] = -1
    for arm in parent.ERP_PORTS:
        events[f"{arm}_residual_uv"] = 0.
    source, train_coverage = parent.prepare_split(panel, events, "train", workers)
    held, assess_coverage = parent.prepare_split(panel, events, "assessment", workers)
    expected = old["coverage"]
    for split, blocks, ledger in (("train", source, train_coverage), ("assessment", held, assess_coverage)):
        people = len(set(section.identity["subject"] for section in blocks))
        counts = [sum(int(block.mask(wave).sum()) for block in blocks) for wave in (0,1)]
        if (len(ledger) != expected[split]["planned_blocks"] or len(blocks) != expected[split]["qualified_blocks"]
                or people != expected[split]["qualified_people"] or counts != expected[split]["optical_sample_counts"]):
            raise ValueError("native replay differs from the parent physical support")
    blocks = source + held
    designs = []
    for section in blocks:
        person, block = section.identity["subject"], section.identity["block"]
        sequence = events[events.subject.eq(person) & events.block.eq(block)]
        designs.append(NativeDesign(section.time, tuple(section.mask(w) for w in (0,1)), person, block,
                                    sequence.display_eeg_s.to_numpy(dtype=float), sequence.side.to_numpy(dtype=float),
                                    sequence.mirror_height.to_numpy(dtype=float)))
    waves = []
    for wave in (0, 1):
        base = np.concatenate([section.common(wave)[design.masks[wave]] for section, design in zip(blocks, designs, strict=True)])
        target = np.concatenate([section.views.difference[design.masks[wave], wave] for section, design in zip(blocks, designs, strict=True)])
        counts = [int(sum(mask)) for mask in (design.masks[wave] for design in designs)]
        source_count = sum(counts[:len(source)])
        source_person = np.repeat([d.subject for d in designs[:len(source)]], counts[:len(source)])
        source_blocks = np.repeat([d.block for d in designs[:len(source)]], counts[:len(source)])
        index = 0
        held_groups = {}
        for count, design in zip(counts[len(source):], designs[len(source):], strict=True):
            held_groups.setdefault(design.subject, []).append(slice(index, index+count))
            index += count
        groups = tuple(tuple(held_groups[person]) for person in sorted(held_groups))
        old_wave = old["wavelengths"][("low", "high")[wave]]
        scale = old_wave["source_fit"]["unsigned"]["source_od_sd"]
        waves.append(WavePanel(base, target, source_person, source_blocks,
                               numeric.source_folds(source_person, source_blocks), groups, source_count, scale))
    return tuple(designs), tuple(waves), expected, file_sha256(checkpoint), cfg


def side_sequences(design, draw, permutations, original=False):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, draw, int(design.subject.removeprefix("sub")), design.block]))
    actual = design.side.copy()
    same_cells = [np.isfinite(design.display) & (design.height == height) for height in (1, 2, 3)]
    if not original:
        for cell in same_cells:
            actual[cell] = rng.permutation(actual[cell])
    matrix = np.repeat(actual[:, None], permutations + 1, axis=1)
    for cell in same_cells:
        for j in range(1, matrix.shape[1]):
            matrix[cell, j] = rng.permutation(actual[cell])
    return matrix


def matrices(designs, all_sides, arm):
    blocks = [fir.event_fir(block.time, block.display, side[:, arm:arm+1])
              for block, side in zip(designs, all_sides, strict=True)]
    return [np.concatenate([matrix[design.masks[wave]] for matrix, design in zip(blocks, designs, strict=True)])
            for wave in (0,1)]


def signal(designs, all_sides):
    blocks = [numeric.smooth_pulse(block.time, block.display, side[:, 0])
              for block, side in zip(designs, all_sides, strict=True)]
    return [np.concatenate([pulse[block.masks[wave]] for pulse, block in zip(blocks, designs, strict=True)])
            for wave in (0,1)]


def compare_fit(wave, pulse, signed_amplitudes, design):
    begin = wave.source_stops_at
    fit = numeric.fit_affine_targets(design[:begin], wave.observed[:begin], pulse[:begin], signed_amplitudes, wave.source_folds)
    forecast = fit.predict(design[begin:])
    target = wave.observed[begin:, None] + pulse[begin:, None] * signed_amplitudes
    error = numeric.group_average(np.abs(forecast - target), wave.held_groups)
    return fit, error, target-forecast


def direct_audit(wave, pulse, parameters, design, fit):
    """Compare all five fits on an actual coordinate before committing full resources."""
    stop = wave.source_stops_at
    mismatch = []
    for j, amplitude in enumerate(parameters):
        y = wave.observed[:stop] + amplitude * pulse[:stop]
        direct = fir.fit_optical_ridge(design[:stop], y, wave.source_people, wave.source_blocks)
        if direct.ridge != fit.penalties[j]:
            raise ValueError("cached affine prediction changed the parent ridge selector")
        difference = float(np.max(np.abs(direct.predict(design[stop:]) - fit.predict(design[stop:])[:,j])))
        if difference > 1e-8:
            raise ValueError("cached affine predictions disagree on the measured design")
        mismatch.append(difference)
    return max(mismatch)


def run_draw(request):
    draw, permutations, bench = request
    blocks, waves = _PANEL
    start = time.monotonic()
    original = draw >= DRAWS
    low_sign = 1. if draw % 2 == 0 else -1.
    signs = np.array([low_sign, -low_sign])
    sides = [side_sequences(block, draw, permutations, original) for block in blocks]
    fingerprint = __import__('hashlib').sha256(b''.join(s[:,0].astype(np.int8).tobytes() for s in sides)).hexdigest()
    pulse = signal(blocks, sides)
    a = signs[:, None] * AMPLITUDES
    baseline = [compare_fit(w, p, a[i], w.base) for i, (w, p) in enumerate(zip(waves, pulse, strict=True))]
    true_x = matrices(blocks, sides, 0)
    expected = []
    max_diff = None
    for index, (wave, b, p) in enumerate(zip(waves, baseline, pulse, strict=True)):
        design = np.column_stack((wave.base, true_x[index]))
        fit, error, _ = compare_fit(wave, p, a[index], design)
        if bench and draw == 0 and index == 0:
            max_diff = direct_audit(wave, p, a[index], design, fit)
        estimate = numeric.hold_projection(b[2], p[wave.source_stops_at:], wave.held_groups)
        y_level = fit.coefficients[-6:-4].mean(axis=0)
        expected.append((estimate, y_level, b[1] - error, fit.penalties))
    observed_od = np.stack([value[2] for value in expected])
    scales = np.array([wave.source_scale for wave in waves])
    observed = (observed_od / scales[:, None, None]).mean(axis=0)
    faked_means = []
    for arm in range(1, permutations+1):
        negative = matrices(blocks, sides, arm)
        alterations = []
        for index, wave in enumerate(waves):
            fake_design = np.column_stack((wave.base, negative[index]))
            _, false_error, _ = compare_fit(wave, pulse[index], a[index], fake_design)
            alterations.append((baseline[index][1] - false_error).mean(axis=0) / scales[index])
        faked_means.append(np.mean(alterations, axis=0))
    fake = np.asarray(faked_means)
    r = np.random.default_rng(fir.SEED).integers(len(observed), size=(4000, len(observed)))
    intervals = np.quantile(observed[r].mean(axis=1), [.025,.975], axis=0)
    true_gain = observed.mean(axis=0)
    p_value = (1 + np.sum(fake >= true_gain, axis=0)) / (permutations+1)
    waves_score = []
    for index, (projection, level, gains, strengths) in enumerate(expected):
        ci = np.quantile(projection[r].mean(axis=1), [.025,.975], axis=0)
        point = projection.mean(axis=0)
        level_true = a[index] * numeric.UNIT_LEVEL_4_TO_8
        true_direction = (level * signs[index] > 0) & ((ci[0] if signs[index] > 0 else -ci[1]) > 0)
        # Zero amplitude is the two-sided null, independent of arbitrary assigned sign.
        false_alarm = bool(ci[0,0] > 0 or ci[1,0] < 0)
        waves_score.append(dict(source_fitted_4_to_8_level_od=level.tolist(), source_selected_ridge=strengths.tolist(),
                                held_projected_4_to_8_level_od=point.tolist(), held_projection_ci95_od=ci.T.tolist(),
                                held_projection_bias_od=(point-level_true).tolist(), truth_4_to_8_level_od=level_true.tolist(),
                                parameter_direction_detected=true_direction[1:].tolist(), zero_two_sided_false_alarm=false_alarm,
                                held_mae_gain_od=gains.mean(axis=0).tolist()))
    return dict(draw=draw, uses_original_side_sensitivity=original, low_wavelength_planted_sign=low_sign,
                schedule_sha256=fingerprint, permutations=permutations, elapsed_s=time.monotonic()-start,
                direct_benchmark_max_delta_od=max_diff, waves=waves_score, held_gain_source_sd=true_gain.tolist(),
                held_gain_ci95_source_sd=intervals.T.tolist(), conditional_permutation_p=p_value.tolist(),
                practical_detection=((intervals[0] > 0) & (p_value <= .05)).tolist())


def draw_summary(records):
    if (len(records) != DRAWS or len(set(row["schedule_sha256"] for row in records)) != DRAWS
            or sum(row["low_wavelength_planted_sign"] > 0 for row in records) != DRAWS // 2):
        raise ValueError("the fixed forty independent balanced design schedules are incomplete")

    def monte_carlo(indicator):
        count = int(sum(indicator))
        return dict(successes=count, draws=DRAWS, fraction=count/DRAWS, ci95_wilson=numeric.wilson(count, DRAWS))

    def numeric_summary(values):
        return dict(median=float(np.median(values)), central95_draw_range=np.quantile(values, [.025,.975]).tolist())

    values = []
    for j, amplitude in enumerate(AMPLITUDES):
        practical = monte_carlo([row["practical_detection"][j] for row in records])
        line = dict(peak_planted_amplitude_od=float(amplitude), level_4_to_8_abs_od=float(amplitude*numeric.UNIT_LEVEL_4_TO_8),
                    practical_mae_detection=practical,
                    held_mae_gain_source_sd=numeric_summary([row["held_gain_source_sd"][j] for row in records]),
                    separate_wavelengths={})
        flags = []
        for wave, label in enumerate(("low", "high")):
            rows = [row["waves"][wave] for row in records]
            sign = [(-1 if wave else 1) * row["low_wavelength_planted_sign"] for row in records]
            info = {"held_projection_bias_aligned_od": numeric_summary([v*r["held_projection_bias_od"][j] for v,r in zip(sign, rows, strict=True)]),
                    "source_coefficient_aligned_od": numeric_summary([v*r["source_fitted_4_to_8_level_od"][j] for v,r in zip(sign, rows, strict=True)]),
                    "held_mae_gain_od": numeric_summary([r["held_mae_gain_od"][j] for r in rows])}
            signal = [r["parameter_direction_detected"][j-1] for r in rows] if j else [r["zero_two_sided_false_alarm"] for r in rows]
            metric = "parameter_direction_detected" if j else "conditional_parameter_false_alarm"
            info[metric] = monte_carlo(signal)
            line["separate_wavelengths"][label] = info
            flags.append(signal)
        if j:
            line["parameter_direction_detected_both"] = monte_carlo(np.logical_and(*flags))
        else:
            line["conditional_parameter_false_alarm_either"] = monte_carlo(np.logical_or(*flags))
        values.append(line)
    return values


def render_results(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    t = np.linspace(0., 16., 161)
    for row in rows[1:]:
        a = row["peak_planted_amplitude_od"]
        axes[0].plot(t, 1000*a*np.sin(np.pi*t/16.)**2, label=f"{1000*a:g}")
    axes[0].axvspan(4, 8, color="#e9efee", zorder=-1)
    axes[0].set(xlabel="Seconds since a single display", ylabel="Planted amplitude (milliodensity)")
    axes[0].legend(title="Peak", frameon=False)
    for region, name, color, symbol in (("practical_mae_detection", "Held MAE", "#1b6c69", "o"),
                                         ("parameter_direction_detected_both", "Parameter direction", "#844521", "s")):
        integer = x if region == "practical_mae_detection" else x[1:]
        for idx in integer:
            entry = rows[idx][region]
            frac = entry["fraction"]
            lo, hi = entry["ci95_wilson"]
            axes[1].errorbar(idx + (.07 if symbol == "s" else -.07), frac, xerr=None,
                             yerr=[[max(frac-lo, 0.)], [max(hi-frac, 0.)]], color=color,
                             fmt=symbol, capsize=3, label=name if idx == integer[0] else None)
    axes[1].set_xticks(x, [f"{1000*r['peak_planted_amplitude_od']:g}" for r in rows])
    axes[1].set(xlabel="Planted peak (milliodensity)", ylabel="Fraction of 40 pseudo-schedules", ylim=(-.06, 1.07))
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "optical_detectability_public.png", dpi=240)
    plt.close(fig)


def run(output, workers, bench):
    global _PANEL
    wall_start = time.monotonic()
    designs, waves, coverage, checkpoint, cfg = retained_data(output, workers)
    _PANEL = (designs, waves)
    prepared_seconds = time.monotonic() - wall_start
    status = dict(config_sha256=CONFIG_SHA, parent_model_checkpoint_sha256=checkpoint, coverage=coverage,
                  runner_sha256=file_sha256(__file__), numerical_module_sha256=file_sha256(numeric.__file__))
    context = mp.get_context("fork")
    if bench:
        tasks = [(i, 3, True) for i in range(2)]
        started = time.monotonic()
        with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
            evaluated = list(pool.map(run_draw, tasks))
        n = sum(row["elapsed_s"] for row in evaluated)
        timings = dict(status, status="completed", preparation_seconds=prepared_seconds, draw_wall_seconds=time.monotonic()-started,
                       summed_single_draw_elapsed_s=n, timing_draws=2, permutations_per_draw=3, actual_design_coordinate_waves=2,
                       max_direct_fit_disagreement_od=evaluated[0]["direct_benchmark_max_delta_od"],
                       estimated_serial_elapsed_s_full_draw=(n/2.) * (PERMUTATIONS+2)/5.)
        atomic_json(output / "benchmark.json", timings)
        print(json.dumps(timings, indent=2), flush=True)
        return
    benchmark = output / "benchmark.json"
    preflight = json.loads(benchmark.read_text())
    if any(preflight[key] != value for key, value in status.items()):
        raise ValueError("the numerical benchmark was made against different code or native support")
    pending = output / "replicates"
    pending.mkdir(exist_ok=True)
    manifest = output / "simulation_identity.json"
    if manifest.exists() and json.loads(manifest.read_text()) != status:
        raise ValueError("use a fresh simulation location for altered inputs or code")
    if not manifest.exists():
        atomic_json(manifest, status)
    existed = [j for j in range(DRAWS+2) if (pending / f"draw_{j:02d}.json").is_file()]
    todo = [(j, PERMUTATIONS, False) for j in range(DRAWS+2) if j not in existed]
    print(f"Frozen native design loaded in {prepared_seconds:.2f}s; workers {workers}; existing {len(existed)} draws", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for result in pool.map(run_draw, todo):
            atomic_json(pending / f"draw_{result['draw']:02d}.json", result)
            print(f"Simulation {result['draw']+1:02d}/{DRAWS+2}: {result['elapsed_s']:.1f}s", flush=True)
    source = [json.loads((pending / f"draw_{j:02d}.json").read_text()) for j in range(DRAWS+2)]
    rows = draw_summary(source[:DRAWS])
    render_results(output, rows)
    summary = dict(status, status="completed", experiment_id=cfg["experiment_id"], repeats=DRAWS,
                   permutations=PERMUTATIONS, seed=SEED, workers=workers,
                   resource_benchmark_sha256=file_sha256(benchmark), synthetic_on_retained_measured_noise=True,
                   conditional_synthetic_detection=rows, original_direction_sensitivity=source[DRAWS:],
                   replicate_sha256={f"{j:02d}": file_sha256(pending / f"draw_{j:02d}.json") for j in range(DRAWS+2)})
    atomic_json(output / "summary_public.json", summary)
    print(f"Finished: {file_sha256(output / 'summary_public.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("the measured-noise simulation supports one to sixteen concurrent draws")
    cfg = yaml.safe_load(CONFIG.read_text())
    output = ROOT / cfg["output"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "summary_public.json").exists() or args.benchmark and (output / "benchmark.json").exists():
            sys.exit("a completed result or benchmark already exists at this frozen identity")
        run(output, args.workers, args.benchmark)


if __name__ == "__main__":
    main()
