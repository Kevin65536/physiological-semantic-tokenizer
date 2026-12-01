"""Combine the completed three-round public screens without pooling tasks or vocabularies."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.utils.io import write_json

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "experiments/configs/physiology_semantic_tokenizer"
CONTRACT = yaml.safe_load((CONFIGS / "four_stream_task_readout_v1.yaml").read_text())
RUN = (ROOT / CONTRACT["output"]).parent
SHORTLIST = [
    ("mental_arithmetic", 1201, "typed_long_reader", "no_cross_long_reader", "continuation/typed"),
    ("mental_arithmetic", 1217, "typed_repeat_reader", "no_cross_repeat_reader", "repeat/typed"),
    ("wg", 1201, "pooled_reader", "no_cross_reader", "pooled"),
    ("wg", 1217, "pooled_repeat_reader", "no_cross_repeat_short_reader", "repeat/pooled"),
]


def completed(relative):
    path = RUN / relative / "summary.json"
    record = json.loads(path.read_text())
    if record["status"] != "completed":
        raise ValueError(f"incomplete result: {path}")
    return record


def compare(pp, task, candidate, reference):
    people = pp[pp.task.eq(task)]
    a = people[people.method == candidate].set_index("subject")
    b = people[people.method == reference].set_index("subject")
    if not a.index.equals(b.index) or len(a) < 3 or not a.events.equals(b.events):
        raise ValueError(f"unmatched people for {task}/{candidate}/{reference}")
    d = a.ba - b.ba
    f1 = (a.macro_f1 - b.macro_f1).mean()
    threshold = CONTRACT["engineering_threshold"]
    return dict(task=task, candidate=candidate, reference=reference, ba=a.ba.mean(), macro_f1=a.macro_f1.mean(),
                delta_ba=d.mean(), delta_macro_f1=f1, positive=int((d > 1e-12).sum()), people=len(d),
                meets=bool(d.mean() >= threshold["paired_mean_ba_increase"] and
                           f1 >= -threshold["allowed_mean_f1_decrease"] and
                           (d > 1e-12).mean() >= threshold["paired_positive_people_fraction"]),
                declined_people=" ".join(d[d < -1e-12].index))


def attribute_figure():
    frames = []
    for suite, seconds in (("attribute_readout", 2), ("attribute_context", 6)):
        for seed in (17, 43):
            completed(f"{suite}/seed_{seed}")
            p = pd.read_csv(RUN / suite / f"seed_{seed}/physical_people.csv")
            if p.isna().any().any() or p.seed.ne(seed).any():
                raise ValueError("incomplete attribute evidence")
            frames.append(p.assign(seconds=seconds))
    d = pd.concat(frames, ignore_index=True)
    cells = d.groupby(["task", "seed", "seconds", "modality", "branches"]).nmse.mean().reset_index()
    cells.to_csv(RUN / "attribute_comparison.csv", index=False)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4), constrained_layout=True)
    for (mod, seed), ax in zip([(0, 17), (0, 43), (1, 17), (1, 43)], axs.flat, strict=True):
        group = cells[(cells.modality == mod) & (cells.seed == seed)]
        tasks = ["mental_arithmetic", "wg", "motor_imagery", "nback"]
        for idx, (scope, branch, marker, color) in enumerate([
            (2, "S", "s", "#5485a2"), (2, "O", "^", "#bb7846"), (2, "SO", "o", "#205b46"),
            (6, "SO", "D", "#8b507f"),
        ]):
            scores = group[group.seconds.eq(scope) & group.branches.eq(branch)].set_index("task").loc[tasks].nmse
            ax.scatter(np.arange(4) + (idx-1.5)*0.10, scores, marker=marker, color=color,
                       label=f"{scope} s  {branch}", s=50)
        ax.set_xticks(np.arange(4), ["MA", "WG", "MI", "n-back"])
        ax.set_ylabel("Attribute NMSE (log scale)")
        ax.set_yscale("log")
        ax.set_ylim((.48, .92) if mod == 0 else (.10, 8))
        ax.set_title(f"{'EEG' if mod == 0 else 'HbO/HbR'} · vocabulary seed {seed}")
        ax.grid(axis="y", which="both", alpha=.23)
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Held-person recovery of eight measured attributes per modality\n"
                 "Equal weight per attribute and person within task · lower is better")
    fig.savefig(RUN / "attribute_comparison.png", dpi=220)
    plt.close(fig)


def main():
    upstream = ["reader", "reader_long", "reader_repeat", "physiology/replay_v2",
                "physical_pairing", "downstream/repeat"]
    records = {p: completed(p) for p in upstream}
    pp = pd.read_csv(RUN / "downstream/repeat/people.csv").query("scope == 'people'").sort_values("subject")
    rows, frontier = [], []
    for task, seed, model, no_cross, relative in SHORTLIST:
        arm = model.split("_")[0]
        source = "paths/" + relative
        completed(source)
        paths = pd.read_csv(RUN / source / "endpoints.csv")
        selected = paths[paths.task.eq(task)]
        if len(selected) != 32:
            raise ValueError("incomplete matched intervention grid")
        no_cross_eeg = no_cross + "_eeg"
        no_cross_hb = no_cross + "_hb"
        refs = ["id_ordered", "historical_reader", f"{arm}_seed_{seed}_random", no_cross,
                "raw_eeg", "raw_hb", "raw_late_fusion", "raw_ordered"]
        refs.extend(n for n in [no_cross_eeg, no_cross_hb] if n in pp.method.values)
        comparisons = [compare(pp, task, model, reference) for reference in refs]
        rows.extend(comparisons)
        local = {row["reference"]: row for row in comparisons}
        frontier.append(dict(task=task, reader_initialization=seed, candidate=model,
                             mean_ba=comparisons[0]["ba"], mean_macro_f1=comparisons[0]["macro_f1"],
                             ba_over_ids=local["id_ordered"]["delta_ba"],
                             ba_over_random=local[f"{arm}_seed_{seed}_random"]["delta_ba"],
                             ba_over_equal_budget_no_cross=local[no_cross]["delta_ba"],
                             ba_over_conventional_fusion=local["raw_ordered"]["delta_ba"],
                             source_intervention_cells=len(selected),
                             source_intervention_pass=int(selected.passes_engineering_threshold.sum()),
                             tokenizer="expanded-v2 joint_17 frozen",
                             practical_gain_over_id=local["id_ordered"]["meets"],
                             practical_gain_over_raw=local["raw_ordered"]["meets"]))
    pd.DataFrame(rows).to_csv(RUN / "shortlist_comparisons.csv", index=False)
    pd.DataFrame(frontier).to_csv(RUN / "pareto.csv", index=False)
    attribute_figure()
    scores = pp.groupby(["task", "method"]).agg(ba=("ba", "mean"), f1=("macro_f1", "mean"))
    best = {}
    for task in ("mental_arithmetic", "wg"):
        subset = scores.loc[task].loc[["raw_ordered", "raw_eeg", "raw_hb", "raw_late_fusion"]]
        name = subset.ba.idxmax()
        group = [row for row in frontier if row["task"] == task]
        best[task] = dict(conventional_reference=name, reference_ba=subset.at[name, "ba"],
                          fixed_vocabulary_shortlist=[r["candidate"] for r in group],
                          shortlist_ba_mean_of_reader_seeds=np.mean([r["mean_ba"] for r in group]),
                          shortlist_macro_f1_mean_of_reader_seeds=np.mean([r["mean_macro_f1"] for r in group]))
    paired_paths = {task: int(pd.read_csv(RUN / "paths/repeat" / arm / "paired_seed_endpoints.csv")
                              .passes_at_both_seeds.sum())
                    for task, arm in [("mental_arithmetic", "typed"), ("wg", "pooled")]}
    supported = [task for task, n in paired_paths.items() if n and
                 all(r["practical_gain_over_raw"] for r in frontier if r["task"] == task)]
    write_json(RUN / "summary.json", dict(
        status="completed", experiment_id="TK-FOUR-STREAM-ITERATION-20261201",
        base_head="69c6bfe78ffd1f09cb313e8cfb3da44775eb969a",
        evidence_scope="Reused public train and development; 29 training and 9 development people, 2471/706 events in four tasks. Offline 30 s windows; one ID/branch/site per 2 s.",
        engineering_thresholds=dict(downstream=CONTRACT["engineering_threshold"],
                                    masked_advantage_bits_per_id=0.02, interventional_advantage_bits_per_id=0.01,
                                    interventional_positive_person_fraction=0.75),
        current_best=best,
        pareto="pareto.csv", paired_downstream_contrasts="shortlist_comparisons.csv",
        joint_endpoint_satisfied=bool(supported), replicated_intervention_cells=paired_paths,
        promotion="Retain the two frozen-reader task comparisons and Hb family evidence; conventional ordered EEG+Hb attributes remain the MA/WG performance reference.",
        rounds=[
            dict(round=1, hypothesis="Separate input representation and readout limitations with frozen full-view labels.",
                 main_arms=["typed_192","no_cross_192","pooled_192"], baselines="audit/baseline_identity.csv",
                 outcomes=["reader/summary.json","downstream/candidate/summary.json","physiology/replay_v2/summary.json"],
                 decision="Learning curve and rare exposure support a length-only comparison; score fixed IDs in measured attribute coordinates."),
            dict(round=2, hypothesis="More reader exposure or train-only physical calibration could retain useful task information.",
                 main_arms=["typed_1152","no_cross_1152","central_code_attribute_calibration (vocabulary seeds 17, 43)"],
                 outcomes=["reader_long/summary.json","downstream/long/summary.json","attribute_readout","physical_pairing/summary.json","paths/continuation/typed/endpoints.csv"],
                 decision="Repeat long typed for MA and short pooled for WG with matched no-cross. Raw donor and physical prediction screens do not support a pairing loss."),
            dict(round=3, hypothesis="Assess reader initialization and whether a six-second neighborhood improves two-second physical readout.",
                 main_arms=["typed_1152_repeat","pooled_192_repeat","no_cross_1152_repeat with exact 192 snapshot","six_second_attribute_calibration (vocabulary seeds 17, 43)"],
                 outcomes=["reader_repeat/summary.json","downstream/repeat/summary.json","paths/repeat","attribute_context","attribute_comparison.csv"],
                 decision="Retain attribution to fixed vocabularies and stop at the planned three-round review.")],
        physiology=dict(motif="physiology/replay_v2", empirical_attribute_pairing="physical_pairing",
                        examples="audit", model_interventions="paths",
                        invariant="Reader optimization and linear attribute calibration leave the frozen tokenizer, v3 decoder, voltage interface and four dictionaries unchanged."),
        continuation=dict(state="stopped_at_three_round_review", independent_tokenizer_initializations=0,
                          reason="Both vocabulary seeds share the seed-17 parent. No candidate established superiority on correct cross-modal pairing and the conventional task references. Independent from-scratch replication remains open.",
                          next_evidence="Prioritize recovering MA EEG attributes lost before or at the current readout. Use frozen Hb family, reference and transition controls as retained diagnostics. Any independent tokenizer confirmation needs a separately versioned parent and fresh vocabulary mapping."),
        source_summaries={k: k+"/summary.json" for k in records},
    ))


if __name__ == "__main__":
    main()
