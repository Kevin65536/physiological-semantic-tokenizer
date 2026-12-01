"""Audit public frozen four-stream candidates against retained event and anchor replay."""
from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

import evaluate_four_stream_tasks as downstream
import train_fixed_span_reader as fixed
from export_span_atlas import DEFAULT, roster
from src.analysis.span_atlas import burst_envelope, spectrum
from src.utils.io import file_sha256

ROOT = fixed.ROOT
CONFIG = fixed.CONFIG.with_name("four_stream_example_audit_v1.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
OUT = ROOT / CFG["output"]
SOURCE = fixed.PARENT.parent.parent
STREAMS = ("EEG-S", "EEG-O", "Hb-S", "Hb-O")
COLORS = ("#146188", "#9a4e2d", "#764084", "#40764d")
LEFT = np.arange(-5, 25, 2)
CENTERS = LEFT + 1


def path_str(path):
    return str(path.relative_to(ROOT))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def baseline_index():
    specs = [
        ("typed v1", "typed_span/20261127_v1", "summary.json",
         "Aligned seed 17; frozen or jointly updated; fit seeds 17/43, 192 steps",
         "N-back; 309/91 events, 15/4 people; 4 EEG/Hb sites; separate v3 G0 anchors",
         "Own and parent masked ID log score, teacher reconstruction, source permutation"),
        ("expanded typed v2", "typed_span_expanded/20261127_v2", "summary.json",
         "Aligned seed 17; each joint fit updates four K8192/8192/1024/1024 vocabularies; seeds 17/43, 1536 steps",
         "MA/MI/WG/n-back; 2471/706 events, 29/9 people; paired clocks [-5,+25) s; 4 sites per modality",
         "Training-derived family alignment, paired/order matches, masked ID log score"),
        ("physiology atlas v2", "typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2",
         "verification.json", "Expanded v2 joint seed-specific dictionaries; all-channel v1 readers in reader panels",
         "Expanded ledger; dense member replay seed 17; 17 development person-task reader examples; separate G0 anchors",
         "Measurements, native geometry, orders, context, masked behavior"),
        ("all-channel span v1", "all_channel_span/20261127_v1", "evaluation_v1/summary.json",
         "Expanded joint seed-specific frozen tokenizers, all-native reader with geometry; seeds 17/43, 1536 steps",
         "Same four-task event ledger; 706 development events, 9 people; all valid native sites",
         "Full vs off-at-scoring cross messages on fixed IDs, span/region/whole"),
        ("n-back screen and order check", "nback_function_screen/20261127_v1", "summary.json",
         "Aligned seed-17 single VQ EEG K8192 and Hb K1024, continuous and frozen ID probes",
         "N-back; 309/91 events, 15/4 people; [-5,+25) s; F1/F2/P3/P4 and AFF3h/AFF4h/P3h/P4h",
         "Person mean BA, ordinal and person+ordinal holdout, Hb prediction, EEG injection"),
        ("task pattern expansion", "task_pattern_expansion/20261127_v1", "summary.json",
         "Aligned seed-17 single VQ, frozen train families and conventional attributes",
         "MA/MI/WG; 2162/615 events; six EEG and four Hb sites; [-5,+25) s with native clocks",
         "Same-record scalar AUC, ordered probes and true vs within-condition donor, native EEG bands"),
        ("full-QC", "dual_component_tokenizer/20261124_full_qc_retrain_v1", "evaluation/retrained/completion.json",
         "Cross-branch innovation EEG, local pilot/residual/frequency roles (14-bit); joint Hb S/O native readout (129/257)",
         "Four datasets, 16 ordinary development people; QC-admitted v3 G0 30 s crops",
         "Paired X/S/O NMSE and native-unit word attributes; separate bundle and vocabulary"),
    ]
    rows = []
    for name, folder, record, model, input_scope, endpoint in specs:
        source = SOURCE / folder / record
        value = json.loads(source.read_text())
        if value["status"] not in {"completed", "passed"}:
            raise ValueError(f"incomplete baseline {name}")
        rows.append(dict(name=name, model=model, input_scope=input_scope, endpoint=endpoint,
                         record=path_str(source), record_sha256=file_sha256(source)))
    pd.DataFrame(rows).to_csv(OUT / "baseline_identity.csv", index=False)
    atlas = DEFAULT / "atlas_v2"
    views = pd.read_csv(atlas / "views.csv")
    views.insert(0, "pdf_page", np.arange(1, len(views) + 1))
    reviewed = {"A1", "A8", "B2", "D1", "F4", "G5", "G8", "hb_trajectory", "lag_population"}
    views[views.view.isin(reviewed)].to_csv(OUT / "historical_views.csv", index=False)

    refs = []
    for path in (
        *[SOURCE / f"typed_span/20261127_v1/fits/{arm}_{seed}/done.json" for seed in (17, 43)
          for arm in ("frozen", "joint", "no_lag", "no_anchor", "ss_only")],
        *[fixed.PARENT / f"fits/{arm}_{seed}/done.json" for seed in (17, 43) for arm in ("joint", "no_lag")],
        *[SOURCE / f"all_channel_span/20261127_v1/seed_{seed}/summary.json" for seed in (17, 43)],
        SOURCE / "nback_function_screen/20261127_v1/order_check_v1/summary.json",
        SOURCE / "dual_component_tokenizer/20261124_full_qc_retrain_v1/bundle.json",
        SOURCE / "dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/result_check_v1/verification.json",
    ):
        item = dict(record=path_str(path), record_sha256=file_sha256(path))
        weights = path.with_name("checkpoint.pt" if path.parent.name.startswith("seed_") else "weights.pt")
        if path.name == "done.json" or path.parent.name.startswith("seed_"):
            item["checkpoint"] = path_str(weights)
            item["checkpoint_sha256"] = file_sha256(weights) if weights.is_file() else None
        if path.name == "bundle.json":
            bundle = json.loads(path.read_text())
            for mod in ("eeg", "hb", "scales"):
                ref = path.parent / bundle[mod]["path"]
                if file_sha256(ref) != bundle[mod]["sha256"]:
                    raise ValueError(f"full-QC bundle drift {mod}")
                item[mod] = bundle[mod]
        refs.append(item)
    write_json(OUT / "baseline_artifacts.json", refs)


def choose_cases(predictions, meta, method, task, rng):
    admitted = meta.loc[meta.split.eq("validation") & meta.task.eq(task), ["id", "condition", "subject", "record"]]
    scores = predictions.loc[predictions.scope.eq("people") & predictions.task.eq(task) &
                             predictions.method.eq(method)].set_index("id")
    if not scores.index.is_unique or set(scores.index) != set(admitted.id):
        raise ValueError("event scores differ from the admitted held-person population")
    scores = scores.loc[admitted.id]
    for key in ("condition", "subject", "record"):
        np.testing.assert_array_equal(scores[key], admitted[key])
    labels = downstream.TASKS[task]
    score = scores.loc[:, ["score_" + y for y in labels]].to_numpy()
    truth = np.asarray([labels.index(x) for x in admitted.condition])
    truth_score = score[np.arange(len(score)), truth]
    wrong = np.where(np.arange(len(labels)) == truth[:, None], -np.inf, score).max(1)
    margin = truth_score - wrong
    if not np.isfinite(margin).all():
        raise ValueError("nonfinite readout margin")
    cutoff = float(np.quantile(margin, 0.1))
    difficult = next(k for k in np.argsort(margin, kind="stable") if k != 0 and margin[k] <= cutoff)
    remaining = np.setdiff1d(np.arange(len(admitted)), [0, difficult])
    random = int(rng.choice(remaining))
    return [(key, int(admitted.index[k]), float(margin[k]), cutoff, len(admitted))
            for key, k in (("fixed", 0), ("random", random), ("worst", difficult))]


def teacher_board(index, replay, out, task, person, site):
    rows = index.loc[index.task.eq(task) & index.subject.eq(person)].sort_values("mod")
    if len(rows) != 2:
        return None
    if rows.parent.nunique() != 1 or rows.offset.nunique() != 1:
        raise ValueError("teacher anchor modalities are inconsistent")
    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for a in rows.itertuples():
        hz, colors = (200, 1) if a.mod == 0 else (10, 2)
        with np.load(replay / a.file, allow_pickle=False) as z:
            waves = {k: z[k][site].reshape(-1, colors) for k in ("x", "s", "o", "S", "O")}
        np.testing.assert_allclose(waves["s"] + waves["o"], waves["x"], atol=5e-6, rtol=1e-5)
        t = np.arange(len(waves["x"])) / hz
        for c, ax in enumerate(axs[:1] if a.mod == 0 else axs[1:]):
            for k, label, color, style in zip(
                ("x", "s", "o", "S", "O"),
                ("X observation", "v3 teacher S", "v3 residual O", "Integer S", "Integer O"),
                ("#222333", "#137785", "#9a4e2d", "#137785", "#9a4e2d"),
                ("-", "-", "-", "--", "--"), strict=True,
            ):
                ax.plot(t, waves[k][:, c], color=color, ls=style, lw=.85, label=label)
            for edge in range(0, 31, 2):
                ax.axvline(edge, lw=.45, color="#d1d5dc", zorder=0)
            ax.set(ylabel="Frozen scale units", title=a.names.split("|")[site] +
                   (" · EEG" if a.mod == 0 else (" · HbO", " · HbR")[c]))
            ax.grid(axis="y", alpha=.15)
    axs[0].legend(loc="upper right", ncol=5, fontsize=8)
    axs[-1].set(xlabel="Time within the G0 anchor (s)", xlim=(0, 30))
    fig.suptitle(f"{task.replace('_', ' ').title()} / {person} · separate 30 s G0 teacher anchor\n"
                 f"{rows.parent.iloc[0]} +{rows.offset.iloc[0]:g} s")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return path_str(out)


@torch.inference_mode()
def span_probabilities(reader, cross, data, grid, books, ids, event):
    [row] = np.flatnonzero(grid["indices"] == event)
    result = {}
    for m in range(2):
        ix, hidden, corrupted = fixed.select_grid(grid, [row], m, CFG["mask"])
        np.testing.assert_array_equal(ix, [event])
        source = 1 - m
        src = fixed.code_vectors(books[source], ids[ix, 2 * source:2 * source + 2])
        target = fixed.code_vectors(books[m], corrupted)
        logits = reader(src, target, data["xy"][ix], hidden, m, (0, 1) if cross else (), "joint")
        for b, logit in enumerate(logits):
            k = 2 * m + b
            p = logit[0].softmax(-1)
            truth = torch.as_tensor(ids[event, k].astype(np.int64))
            p_true = p.gather(-1, truth.unsqueeze(-1)).squeeze(-1).numpy()
            p_top, top = p.max(-1)
            result[k] = (hidden[0].numpy(), p_true, p_top.numpy(), top.numpy())
    return result


def read_wave(replay, modality, kind, event, site, scales):
    value = np.load(replay / f"{modality}{kind}.npy", mmap_mode="r", allow_pickle=False)
    return value[event, site] * scales[modality, site]


def event_board(event, case, out, data, replay, meta, ids, families, scores, method, probs, limits,
                teacher_link, *, comparison=None):
    site = 0
    info = meta.iloc[event]
    eig = ids[event, :, site]
    family = np.stack([m[eig[b]] for b, m in enumerate(families)])
    scales = np.load(replay / "scale.npy", mmap_mode="r", allow_pickle=False)[event]
    y = {f"{m}{k}": read_wave(replay, m, k, event, site, scales) for m in range(2) for k in ("x", "S", "O")}
    mask = torch.zeros((1, 4, 15), dtype=torch.bool)
    for m in range(2):
        raw = fixed.observed_view(data["raw"][m][event:event + 1], mask, m, data["gain"])
        np.testing.assert_allclose(y[f"{m}x"], raw[0, site].numpy() * scales[m, site], rtol=2e-5, atol=2e-5)
    names = fixed.expanded.CFG["sites"][info.task]
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), layout="constrained")
    unit = "µM" if info.dataset == "simultaneous_eeg_nirs" else "Repo relative Hb"
    ax = axes[0, 0]
    time = -5 + np.arange(6000) / 200
    x, s, o = (y["0" + k].ravel() for k in ("x", "S", "O"))
    ax.plot(time, x, c="#222333", lw=.7, label="X")
    ax.plot(time, s + o, c="#146188", lw=.75, label="Integer S + O")
    ax.set(title=f"{names[0][site]} · 200 Hz cached EEG", ylabel="µV", ylim=limits["eeg"])
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[0, 1]
    t = -5 + np.arange(300) / 10
    h, hs, ho = (y["1" + k].reshape(-1, 2) for k in ("x", "S", "O"))
    for c, (color, label) in enumerate(zip(("#a33939", "#22588c"), ("HbO", "HbR"), strict=True)):
        ax.plot(t, h[:, c], c=color, lw=1.15, label=label + " X")
        ax.plot(t, (hs + ho)[:, c], c=color, lw=1.05, ls="--", label=label + " integer")
    ax.set(title=f"{names[1][site]} · 10 Hz Hb referenced to first 5 s", ylabel=unit, ylim=limits["hb"])
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax = axes[1, 0]
    _, xenv = burst_envelope(x)
    _, denv = burst_envelope(s + o)
    ax.plot(time, xenv, c="#222333", lw=.9, label="X")
    ax.plot(time, denv, c="#146188", lw=.9, label="Integer S + O")
    ax.set(title="EEG α envelope from 8–13 Hz offline bandpass", ylabel="µV", ylim=limits["envelope"])
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1, 1]
    for v, color, label in ((y["0x"], "#222333", "X"), (y["0S"], COLORS[0], "Integer S"),
                            (y["0O"], COLORS[1], "Integer O"), (y["0S"] + y["0O"], "#794281", "Integer S + O")):
        hz, ps = spectrum(v)
        valid = (hz >= 1) & (hz <= 45)
        ax.semilogy(hz[valid], ps.mean(0)[valid], lw=1, color=color, label=label)
    ax.set(title="EEG mean PSD across 15 consecutive 2 s Hann windows", xlabel="Frequency (Hz)",
           ylabel="µV²/Hz", ylim=limits["psd"])
    ax.legend(loc="upper right", fontsize=7)
    ax = axes[2, 0]
    ax.imshow(family, extent=(-5, 25, 3.5, -.5), aspect="auto", interpolation="nearest",
              vmin=0, vmax=9, cmap="Pastel1")
    for b, row in enumerate(eig):
        for j, e in enumerate(row):
            ax.text(CENTERS[j], b - .12, str(e), ha="center", va="center", fontsize=6.5)
            ax.text(CENTERS[j], b + .24, f"F{family[b, j]}", ha="center", va="center", fontsize=5.6, color="#444b60")
    ax.set(yticks=range(4), yticklabels=STREAMS, title="Exact IDs and branch-specific training families F0–F7")
    ax = axes[2, 1]
    for b, (hidden, true, top, argmax) in probs.items():
        color = COLORS[b]
        vis = hidden[site]
        ax.plot(CENTERS[vis], true[site, vis], ".-", color=color, lw=1, label=STREAMS[b])
        ax.plot(CENTERS[vis], top[site, vis], "x--", color=color, lw=.8, alpha=.7)
    ax.set(yscale="log", title="Fixed span mask · target ID (●) and maximum (×)",
           ylabel="Reader softmax probability", ylim=limits["probability"])
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax = axes[3, 0]
    for m, marker, label, color in ((0, "o", "EEG", "#22588c"), (1, "^", "Hb pair", "#a33939")):
        with np.load(replay / f"native_{event}_{m}.npz", allow_pickle=False) as z:
            matched = z["names"][z["paired_sites"]]
            np.testing.assert_array_equal(matched, names[m])
            px, py = z["xy"].T
            native_valid = z["valid"].all(axis=-1)
            px, py = px[native_valid], py[native_valid]
            qx, qy = z["xy"][z["paired_sites"]].T
            ax.scatter(px, py, alpha=.2, s=14, marker=marker, color=color)
            ax.scatter(qx, qy, label=label, s=36, marker=marker, color=color)
            for j, (name, x0, y0) in enumerate(zip(matched, qx, qy, strict=True)):
                ax.annotate(name, (x0, y0), xytext=(3, 4 if m else -10), textcoords="offset points",
                            fontsize=8, color=color, weight="bold" if j == site else "normal")
    ax.legend(loc="upper right", fontsize=8)
    ax.set(title="Native sensor positions · selected replay site in bold", xlabel="Native x", ylabel="Native y",
           aspect="equal", xlim=(-1.12, 1.12), ylim=(-1.12, 1.12))
    ax = axes[3, 1]
    task_probabilities = comparison is not None
    if comparison is None:
        comparison = (method, "id_ordered", "raw_ordered", "historical_reader")
    labels = downstream.TASKS[info.task]
    group = scores.loc[scores.id.eq(info.id) & scores.scope.eq("people")].set_index("method")
    width = .22
    for j, label in enumerate(labels):
        value = [group.loc[name, "score_" + label] for name in comparison]
        ax.barh(np.arange(len(comparison)) + (j - (len(labels) - 1) / 2) * width, value, height=width,
                color=COLORS[j], label=label + (" (true)" if label == info.condition else ""))
    ax.set(yticks=range(len(comparison)), yticklabels=tuple(x.replace("_", " ") for x in comparison),
           title="Full-window held-person task readout",
           xlabel="Task softmax probability" if task_probabilities else "Uncalibrated ridge score",
           xlim=(0, 1) if task_probabilities else limits["ridge"])
    ax.axvline(0, color="#888888", lw=.6)
    ax.legend(fontsize=8)
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0], axes[2, 0], axes[2, 1]]:
        ax.axvline(0, color="#6b6d75", ls=":", lw=.8, zorder=0)
        ax.set(xlim=(-5, 25), xlabel="Time from event marker (s)")
    anchor_caption = ("separate G0 teacher anchor indexed" if teacher_link else
                      "no retained same-person G0 teacher anchor")
    fig.suptitle(f"{info.task.replace('_', ' ').title()} / {case} case · {info.subject}, {info.record}, event {info.event}\n"
                 f"Offline 30 s support, 2 s slots · {anchor_caption}")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    for k, p in probs.items():
        for tag, val in zip(("mask", "p_true", "p_max", "argmax"), p, strict=True):
            y[f"B{k}_{tag}"] = val
    np.savez_compressed(out.with_suffix(".npz"), **y, ids=ids[event], family=family, case=info.id,
                        eeg_native=data["raw"][0][event, site].numpy() * scales[0, site],
                        hb_unreferenced_native=data["raw"][1][event, site].numpy() * scales[1, site])
    return dict(
        eeg_rms_error_uV=float(np.sqrt(np.mean((s + o - x) ** 2))),
        eeg_alpha_envelope_rms_ratio=float(np.linalg.norm(denv) / np.linalg.norm(xenv)),
        hbo_rms_error=float(np.sqrt(np.mean(((hs + ho)[:, 0] - h[:, 0]) ** 2))),
        hbr_rms_error=float(np.sqrt(np.mean(((hs + ho)[:, 1] - h[:, 1]) ** 2))),
        hb_unit=unit,
        signed_so_energy_cross=dict(
            eeg_uV2=float(2 * np.mean(s * o)), hb=[float(v) for v in 2 * np.mean(hs * ho, axis=0)]
        ),
        focus_site_hidden_bits={STREAMS[b]: float(-np.log2(p[1][site, p[0][site]]).mean())
                                for b, p in probs.items()},
    )


def member_card(event, out, replay, meta, ids):
    site, slot = 0, 6
    row = meta.iloc[event]
    hold = meta.split.eq("validation") & meta.task.eq(row.task)
    scales = np.load(replay / "scale.npy", mmap_mode="r", allow_pickle=False)
    f, axes = plt.subplots(2, 3, figsize=(12, 6.5), layout="constrained")
    support = []
    member_rows = []
    for b in range(4):
        code = ids[event, b, site, slot]
        local, matching_slot = np.where(ids[hold, b, site] == code)
        ev = np.flatnonzero(hold)[local]
        m = b // 2
        size = 20 if m else 400
        time = np.arange(size) / (10 if m else 200)
        arr = np.load(replay / f"{m}x.npy", mmap_mode="r", allow_pickle=False)
        obs = arr[ev, site, matching_slot].reshape(len(ev), size, -1) * scales[ev, m, site, None, None]
        people = meta.subject.iloc[ev].to_numpy()
        support.append(dict(branch=STREAMS[b], code=int(code), members=len(ev),
                            people=len(np.unique(people)), events=len(np.unique(ev))))
        for e, d in zip(ev, matching_slot, strict=True):
            member_rows.append(dict(branch=STREAMS[b], code=int(code), id=meta.id.iloc[e],
                                    subject=meta.subject.iloc[e], slot=int(d), onset_seconds=int(LEFT[d])))
        for c in range(2 if m else 1):
            ax = axes.flat[b if not m else 2 * b - 2 + c]
            avg = np.stack([obs[people == p, :, c].mean(0) for p in np.unique(people)])
            lower, upper = np.percentile(obs[:, :, c], [10, 90], axis=0)
            ax.fill_between(time, lower, upper, color=COLORS[b], alpha=.23)
            ax.plot(time, avg.T, c=COLORS[b], alpha=.55, lw=.75)
            ax.plot(time, obs[(ev == event) & (matching_slot == slot), :, c][0], c="#151b2c", lw=1.05)
            suffix = (" HbO", " HbR")[c] if m else ""
            unit = ("µM" if row.dataset == "simultaneous_eeg_nirs" else "Relative Hb") if m else "µV"
            ax.set(title=f"{STREAMS[b]} ID {code}{suffix}\n{len(ev)} slots from {len(avg)} people",
                   xlabel="Seconds inside slot", ylabel=unit, xlim=(0, 2))
    f.suptitle(f"Real held-person members at the same task and sensor · focus slot [{LEFT[slot]:g}, {LEFT[slot] + 2:g}) s\n"
               "Black is the selected event · colored lines are person means · shading is member P10–P90")
    f.savefig(out, dpi=220)
    plt.close(f)
    pd.DataFrame(member_rows).to_csv(out.with_suffix(".csv"), index=False)
    return support


def common_limits(cases, replay, probs, scores, meta, method):
    waves = {k: [] for k in ("eeg", "hb", "envelope", "psd", "probability", "ridge")}
    for _, e, *_ in cases:
        scales = np.load(replay / "scale.npy", mmap_mode="r", allow_pickle=False)[e]
        for m, key in enumerate(("eeg", "hb")):
            x, s, o = [read_wave(replay, m, k, e, 0, scales) for k in ("x", "S", "O")]
            words = s + o
            waves[key].extend([x.ravel(), words.ravel()])
            if m == 0:
                waves["envelope"].extend([burst_envelope(v.ravel())[1] for v in (x, words)])
                for value in (x, s, o, words):
                    hz, power = spectrum(value)
                    waves["psd"].append(power.mean(0)[(hz >= 1) & (hz <= 45)])
        for hidden, p_true, p_max, _ in probs[e].values():
            waves["probability"].extend([p_true[0, hidden[0]], p_max[0, hidden[0]]])
        row = meta.iloc[e]
        keep = scores.id.eq(row.id) & scores.scope.eq("people") & scores.method.isin(
            (method, "id_ordered", "raw_ordered", "historical_reader")
        )
        waves["ridge"].append(scores.loc[keep, ["score_" + k for k in downstream.TASKS[row.task]]].to_numpy().ravel())
    limits = {}
    for key, arrays in waves.items():
        v = np.concatenate(arrays)
        lo, hi = float(v.min()), float(v.max())
        if key in {"psd", "probability"}:
            limits[key] = (lo * .72, min(1, hi * 1.38) if key == "probability" else hi * 1.38)
        else:
            pad = (hi - lo) * .045
            limits[key] = ((0 if key == "envelope" else lo - pad), hi + pad)
    return limits


def audit(stage, method, tasks):
    if CFG["scope"] != fixed.CFG["scope"] or CFG["seed"] != fixed.CFG["parent_seed"]:
        raise ValueError("audit must reuse admitted parent coordinates")
    OUT.mkdir(parents=True, exist_ok=True)
    data = fixed.load_panel()
    meta, ids, families = roster(CFG["seed"])
    np.testing.assert_array_equal(meta.id, data["m"].id)
    parent = fixed.load_parent()
    reader, cross = parent.reader, True
    checkpoint = None
    if method != "historical_reader":
        readers, checked = downstream.candidate_readers(parent.reader, stage)
        reader, cross = readers[method]
        checkpoint = checked[method]
    identity = fixed.panel_identity()
    id_string = json.dumps(identity, sort_keys=True)
    grid = fixed.load_eval_grid(id_string)
    np.testing.assert_array_equal(fixed.reference_ids(id_string, data), ids)
    prediction_file = downstream.OUT / stage / "predictions.csv.gz"
    prediction_identity = json.loads(prediction_file.with_name("identity.json").read_text())
    if prediction_identity["data"] != identity:
        raise ValueError("predictions do not reference the audit panel")
    if checkpoint is not None:
        retained = prediction_identity["candidate_checkpoints"].values()
        if not any(all(saved[k] == checkpoint[k] for k in ("path", "sha256")) for saved in retained):
            raise ValueError("predictions do not reference the loaded reader checkpoint")
    scores = pd.read_csv(prediction_file)
    books = fixed.load_books(parent.nets)
    replay = DEFAULT / "replay" / f"seed_{CFG['seed']}"
    with np.load(replay / "books.npz", allow_pickle=False) as lookup:
        for b, book in enumerate(t for pair in books for t in pair):
            np.testing.assert_array_equal(lookup[str(b)], book)
    replay_status = json.loads((replay / "complete.json").read_text())
    if replay_status["pilot"] or replay_status["seed"] != CFG["seed"] or replay_status["seed_events"] != len(meta):
        raise ValueError("incomplete retained waveform replay")
    teacher = pd.read_csv(replay / "teacher.csv")
    rng = np.random.default_rng(CFG["random_case_seed"])
    output = OUT / stage / method
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for task in tasks:
        cases = choose_cases(scores, meta, method, task, rng)
        probs = {e: span_probabilities(reader, cross, data, grid, books, ids, e) for _, e, *_ in cases}
        limits = common_limits(cases, replay, probs, scores, meta, method)
        for case, event, margin, cutoff, eligible in cases:
            prefix = output / f"{task}_{case}"
            row = meta.iloc[event]
            anchor = teacher_board(teacher, replay, output / f"{prefix.name}_teacher.png", task, row.subject, 0)
            measures = event_board(event, case, prefix.with_suffix(".png"), data, replay, meta, ids, families,
                                   scores, method, probs[event], limits, anchor)
            support = member_card(event, output / f"{prefix.name}_members.png", replay, meta, ids)
            results.append(dict(case=case, task=task, subject=row.subject, record=row.record, event=int(row.event),
                                id=row.id, eeg_onset=float(row.eeg_start), hb_onset=float(row.hb_start),
                                eligible=eligible, true_margin=margin, p10_margin=cutoff, teacher_anchor=anchor,
                                event_teacher_scope="Available only in separately indexed public G0 anchor",
                                exact_id_member_support=support, measures=measures,
                                board=path_str(prefix.with_suffix(".png"))))
    write_json(output / "summary.json", dict(status="completed", method=method, stage=stage,
                                             identity=identity, reader_checkpoint=checkpoint,
                                             prediction_file=path_str(prediction_file),
                                             predictions_sha256=file_sha256(prediction_file), cases=results))
    (output / "resolved.yaml").write_text(CONFIG.read_text())


def _scores_with_probabilities(predictions, labels, method):
    columns = [f"score_{label}" for label in labels]
    predictions = predictions.loc[predictions.method.eq(method)].copy()
    logits = torch.as_tensor(predictions[columns].to_numpy())
    predictions.loc[:, columns] = logits.softmax(dim=-1).numpy()
    predictions["method"] = predictions.scope.replace({"people": "paired"}).str.removeprefix("source_")
    predictions["scope"] = "people"
    return predictions


@torch.inference_mode()
def ordered_path_case(model, panel, data, parent, grid, event, predictions, spec, labels):
    import train_four_stream_ordered_tasks as ordered
    from evaluate_four_stream_paths import encode_source

    meta, ids, xy, books, _ = panel
    ix = np.array([event])
    row = meta.iloc[event]
    y = labels.index(row.condition)
    fixed_codes = ordered.vectors(books, ids[ix])
    available = predictions.loc[predictions.id.eq(row.id)].set_index("scope", verify_integrity=True)
    [grid_row] = np.flatnonzero(grid["indices"] == event)
    masked_targets = [fixed.select_grid(grid, [grid_row], modality, CFG["mask"]) for modality in range(2)]
    traces, metrics = {}, []
    span = {}
    donor = None
    path_names = (("Hb-S → EEG-S", "Hb-O → EEG-S", "Hb-S → EEG-O", "Hb-O → EEG-O"),
                  ("EEG-S → Hb-S", "EEG-S → Hb-O", "EEG-O → Hb-S", "EEG-O → Hb-O"))

    for control in ordered.SOURCES:
        if control == "mismatch" and row.donor < 0:
            metrics.append(dict(control=control, status="no_registered_donor", id=row.id))
            continue
        changed_ids, geometry, donor_rows = ordered.source_batch(panel, ix, control, spec)
        vectors = ordered.vectors(books, changed_ids)
        use_cross = control != "no_message"
        scores, paths = model(fixed_codes, xy[ix], source_codes=vectors, source_xy=geometry,
                              use_cross=use_cross, inspect=True)
        fused = scores.mean(1)[0]
        scope = "people" if control == "paired" else f"source_{control}"
        recorded = available.loc[scope]
        expected = recorded[[f"score_{label}" for label in labels]].to_numpy(dtype=float)
        np.testing.assert_allclose(fused.numpy(), expected, atol=2e-5, rtol=2e-5)
        if labels[int(fused.argmax())] != recorded.prediction:
            raise ValueError("terminal task classification failed replay")
        prefix = f"{control}__"
        traces[prefix + "source_ids"] = changed_ids[0]
        traces[prefix + "modality_logits"] = scores[0].numpy()
        traces[prefix + "fused_logits"] = fused.numpy()
        traces[prefix + "source_event"] = np.asarray(meta.id.iloc[donor_rows[0]])
        task_prob = scores[0].softmax(-1)[:, y].numpy()
        fused_prob = float(fused.softmax(-1)[y])
        if control == "mismatch":
            donor = int(donor_rows[0])
        for modality in range(2):
            source = 1 - modality
            target_ix, hidden, target_ids = masked_targets[modality]
            np.testing.assert_array_equal(target_ix, ix)
            np.testing.assert_array_equal(meta.id.iloc[target_ix], [row.id])
            target = fixed.code_vectors(books[modality], target_ids)
            logits = model.reader(vectors[source], target, xy[ix], hidden, modality,
                                  (0, 1) if use_cross else (), "joint", source_xy=geometry[:, source])
            decode_ids = {}
            bits = []
            for branch, (name, logit) in enumerate(zip("SO", logits, strict=True)):
                b = 2 * modality + branch
                truth = torch.as_tensor(ids[event, b].astype(np.int64))
                probs = logit[0].softmax(-1)
                p_true = probs.gather(-1, truth[..., None]).squeeze(-1)
                p_max, top = probs.max(-1)
                hide = hidden[0]
                bits.append(float(-p_true[hide].log2().mean()))
                decode_ids[name] = torch.where(hide, top, torch.as_tensor(target_ids[0, branch].astype(np.int64)))
                traces[prefix + f"branch{b}_mask"] = hide.numpy()
                traces[prefix + f"branch{b}_true_id_probability"] = p_true.numpy()
                traces[prefix + f"branch{b}_completed_id"] = decode_ids[name].numpy()
                if control == "paired":
                    span[b] = (hide.numpy(), p_true.numpy(), p_max.numpy(), top.numpy())
            net = parent.nets[modality]
            completed = net.decode_ids(decode_ids)["sum"].reshape(4, 15, -1).numpy()[0]
            scale = data["scale"][event, modality, 0].item()
            if modality:
                scale /= data["gains"][row.task]
            target_x = fixed.observed_view(data["raw"][modality][ix], torch.zeros_like(hidden), modality,
                                           data["gain"])[0, 0].numpy() * scale
            traces[f"observed_target{modality}"] = target_x
            traces[prefix + f"estimated_target{modality}"] = completed * scale
            replay_error = (completed * scale - target_x)[hidden[0, 0].numpy()]
            branch_changes = (changed_ids[0, 2 * source:2 * source + 2] !=
                              ids[event, 2 * source:2 * source + 2])
            pair_prefix = f"paired__target{modality}"
            for path, path_name in enumerate(path_names[modality]):
                weight_key = f"target{modality}_path{path}_weight"
                message_key = f"target{modality}_path{path}_message"
                if use_cross:
                    weight, message = (value[0].numpy() for value in paths[modality][path])
                    traces[prefix + weight_key] = weight
                    tv = float(np.abs(weight - traces["paired__" + weight_key]).sum(-1).mean() / 2)
                    abstention = float(weight[..., -1].mean())
                else:
                    message = np.zeros_like(traces["paired__" + message_key])
                    tv = abstention = None
                traces[prefix + message_key] = message
                metrics.append(dict(
                    id=row.id, source_id=meta.id.iloc[donor_rows[0]], control=control, status="complete",
                    target=("EEG", "Hb")[modality], path=path_name,
                    changed_source_s_fraction=branch_changes[0].mean(),
                    changed_source_o_fraction=branch_changes[1].mean(),
                    abs_attention_tv=tv, mean_abstention=abstention,
                    message_delta_rms=float(np.square(message - traces["paired__" + message_key]).mean() ** 0.5),
                    task_true_class_probability=float(task_prob[modality]),
                    fused_true_class_probability=fused_prob, fused_class=recorded.prediction,
                    masked_mean_bits_s=bits[0], masked_mean_bits_o=bits[1],
                    masked_wave_rmse=float(np.square(replay_error).mean() ** 0.5),
                    masked_hbo_rmse=float(np.square(replay_error[..., 0::2]).mean() ** 0.5) if modality else None,
                    masked_hbr_rmse=float(np.square(replay_error[..., 1::2]).mean() ** 0.5) if modality else None,
                ))

    if donor is not None:
        for modality, net in enumerate(parent.nets):
            pair = np.array([event, donor])
            source_input = fixed.observed_view(data["raw"][modality][pair],
                                               torch.zeros(2, 4, 15, dtype=torch.bool), modality, data["gain"])
            _, cpu_ids, latents = encode_source(net, source_input)
            scales = data["scale"][pair, modality].numpy()
            if modality:
                scales = scales / data["gains"][row.task]
            native = source_input.numpy() * scales[..., None, None]
            traces[f"donor_measured_source{modality}"] = native
            traces[f"donor_continuous_source{modality}"] = latents.numpy()
            traces[f"donor_cpu_id_agreement{modality}"] = np.asarray(
                (cpu_ids.numpy() == ids[pair, 2 * modality:2 * modality + 2].transpose(0, 2, 3, 1)).mean())
            for item in metrics:
                if item["control"] == "mismatch" and item["target"] != ("EEG", "Hb")[modality]:
                    item["native_source_rms"] = float(np.square(native[1] - native[0]).mean() ** 0.5)
                    item["latent_source_rms"] = float((latents[1] - latents[0]).square().mean().sqrt())
    return span, metrics, traces, donor


def ordered_path_board(path, row, case, seed, donor, labels, traces, metrics):
    import train_four_stream_ordered_tasks as ordered

    fig, axes = plt.subplots(4, 2, figsize=(11.5, 11.0), layout="constrained")
    show = [(c, s) for c, s in zip(ordered.SOURCES, ("Paired", "Messages off", "Time", "Site", "Donor"),
                                   strict=True) if f"{c}__fused_logits" in traces]
    for m, (modality, unit, fs, colors) in enumerate(zip(("EEG", "Hb"),
            ("µV", "µM" if row.dataset == "simultaneous_eeg_nirs" else "Relative Hb"), (200, 10),
            (("#202c3d",), ("#9c3131", "#22588c")), strict=True)):
        ax = axes[0, m]
        x = traces[f"observed_target{m}"].reshape(-1, len(colors))
        t = -5 + np.arange(len(x)) / fs
        for color, v, name in zip(colors, x.T, ("EEG",) if m == 0 else ("HbO", "HbR"), strict=True):
            ax.plot(t, v, color=color, label=f"Paired {name}", lw=.8)
        if donor is not None:
            replacement = traces[f"donor_measured_source{m}"][1, 0].reshape(x.shape)
            for color, v, name in zip(colors, replacement.T, ("EEG",) if m == 0 else ("HbO", "HbR"), strict=True):
                ax.plot(t, v, color=color, label=f"Donor {name}", lw=.75, ls="--", alpha=.7)
        name = fixed.expanded.CFG["sites"][row.task][m][0]
        ax.set(title=f"Measured {modality} source at {name}", ylabel=unit, xlim=(-5, 25))
        ax.legend(ncols=2, fontsize=7)

        ax = axes[1, m]
        base = traces["paired__source_ids"][2*m:2*m+2]
        controls = (("rotate_time", "Time", "#5a3d8d"), ("rotate_site", "Site", "#176957"),
                    ("mismatch", "Donor", "#a55725"))
        for control, label, color in controls:
            k = f"{control}__source_ids"
            if k in traces:
                changed = (traces[k][2*m:2*m+2] != base).mean(1)
                for b, branch in enumerate("SO"):
                    ax.step(CENTERS, changed[b], where="mid", color=color, ls="-" if b == 0 else ":",
                            label=f"{label} {branch}")
        ax.set(title=f"{modality} source IDs changed across four sites", ylabel="Fraction", ylim=(-.05, 1.06))
        ax.legend(ncols=3, fontsize=7, loc="lower right")

        ax = axes[2, m]
        target = 1 - m
        metric = [r for r in metrics if r.get("target") == ("EEG", "Hb")[target] and r["control"] == "paired"]
        if donor is not None:
            for i, record in enumerate(metric):
                key = f"target{target}_path{i}_message"
                d = traces["mismatch__" + key] - traces["paired__" + key]
                ax.plot(CENTERS, np.square(d).mean((0, 2)) ** .5, ".-", label=record["path"])
            ax.legend(ncols=2, fontsize=7)
        else:
            ax.text(.5, .5, "No registered disjoint donor", ha="center", transform=ax.transAxes)
        ax.set(title=f"Donor effect on gated messages from {modality}", ylabel="Message RMS change")
        for ax in axes[:3, m]:
            ax.axvline(0, color="#80848b", lw=.8, ls=":")
            ax.set(xlim=(-5, 25), xlabel="Event-relative time (s)")

    y = labels.index(row.condition)
    task = [[*torch.as_tensor(traces[f"{c}__modality_logits"]).softmax(-1).numpy()[:, y],
             float(torch.as_tensor(traces[f"{c}__fused_logits"]).softmax(-1)[y])] for c, _ in show]
    ax = axes[3, 0]
    for series, name, marker in zip(np.asarray(task).T, ("EEG state", "Hb state", "Fused"), ("o", "s", "D"), strict=True):
        ax.plot(range(len(show)), series, marker=marker, label=name)
    ax.set(title=f"Actual full-window readout · observed class {row.condition}", ylabel="Task softmax probability",
           xticks=range(len(show)), xticklabels=[v for _, v in show], ylim=(0, 1))
    ax.legend(fontsize=7, ncols=3)

    ax = axes[3, 1]
    for name, marker in (("EEG", "o"), ("Hb", "s")):
        rows = {r["control"]: (r["masked_mean_bits_s"] + r["masked_mean_bits_o"]) / 2
                for r in metrics if r.get("target") == name}
        ax.plot(range(len(show)), [rows[k] - rows["paired"] for k, _ in show], marker=marker, label=name)
    ax.axhline(0, color="#80848b", lw=.8)
    ax.set(title="Auxiliary masked completion · relative to paired", ylabel="Hidden-ID cost change (bit/ID)",
           xticks=range(len(show)), xticklabels=[v for _, v in show])
    ax.legend(fontsize=7)
    fig.suptitle(f"{row.task.replace('_', ' ').title()} · {case} · {row.subject}/{row.record}/event {row.event} · seed {seed}\n"
                 "Full target inputs held fixed for task replay · time and site controls intervene on exact IDs")
    fig.savefig(path, dpi=190)
    plt.close(fig)


def audit_ordered(config, tasks, seeds):
    import train_four_stream_ordered_tasks as ordered
    from run_dual_component_tokenizer import owner_lock
    from src.utils.io import save_npz_atomic

    cfg = ordered.read_config(config)
    model_run = ROOT / cfg["output"]
    output = model_run.parent / "audit"
    tasks = tasks or list(cfg["labels"])
    seeds = seeds or list(cfg["seeds"])
    if set(tasks) - set(cfg["labels"]) or set(seeds) - set(cfg["seeds"]):
        raise ValueError("audit task or reader seed outside the frozen design")
    with owner_lock(output):
        started = time.monotonic()
        panel = ordered.load_panel(str(config))
        _, fixed_ids, _, books, identity = panel
        data = fixed.load_panel()
        meta, ids, families = roster(cfg["parent_seed"])
        np.testing.assert_array_equal(meta.id, data["m"].id)
        np.testing.assert_array_equal(meta.id, panel[0].id)
        np.testing.assert_array_equal(ids, fixed_ids)
        grid = fixed.load_eval_grid(json.dumps(identity, sort_keys=True))
        parent = fixed.load_parent(cfg["parent_seed"])
        replay = DEFAULT / "replay" / f"seed_{cfg['parent_seed']}"
        with np.load(replay / "books.npz", allow_pickle=False) as lookup:
            for j, book in enumerate(books[0] + books[1]):
                np.testing.assert_array_equal(lookup[str(j)], book)
        replay_status = json.loads((replay / "complete.json").read_text())
        if replay_status["pilot"] or replay_status["seed"] != cfg["parent_seed"] or replay_status["seed_events"] != len(meta):
            raise ValueError("incomplete retained waveform replay")
        teacher = pd.read_csv(replay / "teacher.csv")
        arm = "pretrained_cross"
        expected = [output / task / f"seed_{seed}" / "summary.json" for task in cfg["labels"] for seed in cfg["seeds"]]
        for task in tasks:
            labels = cfg["labels"][task]
            for seed in seeds:
                fit = ordered.artifact(model_run, task, arm, seed)
                destination = output / task / f"seed_{seed}"
                terminal = destination / "summary.json"
                prediction_file = fit / "predictions.csv.gz"
                checkpoint = fit / "checkpoint.pt"
                fit_record = fit / "done.json"
                provenance = dict(checkpoint_sha256=file_sha256(checkpoint), predictions_sha256=file_sha256(prediction_file),
                                  fit_record_sha256=file_sha256(fit_record), config_sha256=file_sha256(config))
                if terminal.is_file():
                    retained = json.loads(terminal.read_text())
                    if retained["status"] != "completed" or retained["source_identity"] != provenance:
                        raise ValueError(f"completed audit source changed for {task}/seed {seed}")
                    continue
                destination.mkdir(parents=True, exist_ok=True)
                model = ordered.load_task_checkpoint(checkpoint, config)
                saved = pd.read_csv(prediction_file)
                cases = choose_cases(saved, meta, arm, task, np.random.default_rng(CFG["random_case_seed"]))
                audit_rows = _scores_with_probabilities(saved, labels, arm)
                paths = [ordered_path_case(model, panel, data, parent, grid, e, saved[saved.method.eq(arm)],
                                           cfg["source_controls"], labels) for _, e, *_ in cases]
                probs = {case[1]: trace[0] for case, trace in zip(cases, paths, strict=True)}
                limits = common_limits(cases, replay, probs, audit_rows, meta, "paired")
                entries = []
                for (case, e, margin, cutoff, eligible), (span, rows, trace, donor) in zip(cases, paths, strict=True):
                    info = meta.iloc[e]
                    prefix = destination / case
                    anchor = teacher_board(teacher, replay, prefix.with_name(case + "_teacher.png"), task, info.subject, 0)
                    comparison = tuple(source for source in ordered.SOURCES if f"{source}__fused_logits" in trace)
                    measures = event_board(e, case, prefix.with_suffix(".png"), data, replay, meta, ids, families,
                                           audit_rows, "paired", span, limits, anchor, comparison=comparison)
                    members = prefix.with_name(case + "_members.png")
                    support = member_card(e, members, replay, meta, ids)
                    path_figure = prefix.with_name(case + "_paths.png")
                    ordered_path_board(path_figure, info, case, seed, donor, labels, trace, rows)
                    path_table = path_figure.with_suffix(".csv")
                    pd.DataFrame(rows).to_csv(path_table, index=False)
                    save_npz_atomic(path_figure.with_suffix(".npz"), **trace)
                    entries.append(dict(case=case, id=info.id, subject=info.subject, record=info.record,
                                        event=int(info.event), truth=info.condition, true_logit_margin=margin,
                                        p10_margin=cutoff, cases_eligible=eligible, metrics=measures,
                                        donor=None if donor is None else meta.id.iloc[donor],
                                        teacher=anchor, teacher_support="Separate same-person G0 anchor if available",
                                        waveform=path_str(prefix.with_suffix(".png")), path_figure=path_str(path_figure),
                                        path_metrics=path_str(path_table), members=path_str(members), member_support=support))
                write_json(terminal, dict(status="completed", task=task, reader_seed=seed, arm=arm, panel=identity,
                                          source_identity=provenance, checkpoint=path_str(checkpoint),
                                          source_probabilities="Exact frozen IDs for task replay, CPU diagnostic latents only for real donor",
                                          cases=entries))
                print(f"audited {task}/seed {seed}: {len(entries)} cases", flush=True)
        completed = [path_str(run) for run in expected if run.is_file()]
        write_json(output / "summary.json", dict(status="completed" if len(completed) == len(expected) else "partial",
                   selected_runs=completed,
                   seconds=time.monotonic() - started, parent=identity, code_sha256=file_sha256(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("historical", "candidate", "long", "repeat"), default="candidate")
    parser.add_argument("--method", default="pooled_reader")
    parser.add_argument("--task", choices=CFG["tasks"], action="append")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--ordered-config", type=lambda value: ROOT / value)
    parser.add_argument("--ordered-seed", type=int, action="append")
    args = parser.parse_args()
    if args.ordered_config:
        audit_ordered(args.ordered_config, args.task, args.ordered_seed)
    elif args.baseline_only:
        OUT.mkdir(parents=True, exist_ok=True)
        baseline_index()
    else:
        audit(args.stage, args.method, args.task or CFG["tasks"])


if __name__ == "__main__":
    main()
