"""Replay only visible HbR history through the frozen four-bit HbO decoder."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from fetch_open_cmx import atomic_json
import fit_open_hb_color_completion as parent
from run_dual_component_tokenizer import owner_lock
from src.foundation.hb_binned_shapes import pack4, unpack4
from src.utils.io import file_sha256


CONFIG = parent.CONFIG.with_name("open_hb_color_history_replay_v1.yaml")
OUT = parent.OUT.with_name("color_history_replay_v1")
EXPERIMENT = "TK-OPEN-HB-COLOR-HISTORY-REPLAY-v1"
DIRECTION = "HbR_to_HbO"
VISIBLE = 1
CMX_CLIPS = 29
GAP_CLIPS = 2


def cmx_phase(clip):
    """Three equally long stages defined from center time on the 29-clip task."""
    return (3 * (2 * np.asarray(clip) + 1)) // (2 * CMX_CLIPS)


def cmx_pairs(targets, history):
    """Enumerate native history candidates using identities only."""
    within = {(person, site): group for (person, site), group in history.groupby(["subject", "site"], sort=True)}
    across = {(site, clip): group for (site, clip), group in history.groupby(["site", "clip"], sort=True)}
    same, other = [], []
    for row in targets.itertuples():
        previous = row.clip - 1
        local = within[row.subject, row.site]
        clips = local["clip"].to_numpy()
        take = ((cmx_phase(clips) == cmx_phase(previous)) & (np.abs(clips - previous) >= GAP_CLIPS)
                & (np.abs(clips - row.clip) >= GAP_CLIPS))
        peers = across[row.site, previous]
        same.extend((row.Index, idx) for idx in local.index[take])
        other.extend((row.Index, idx) for idx in peers.index[peers.subject.ne(row.subject)])
    return np.asarray(same, dtype=int).reshape(-1, 2), np.asarray(other, dtype=int).reshape(-1, 2)


def ma_pairs(ledger):
    pairs = []
    for selector in (parent.train_derangement, parent.held_donors):
        donor = selector(ledger)
        take = np.flatnonzero(donor >= 0)
        pairs.append(np.column_stack((take, donor[take])))
    return tuple(pairs)


def common_pairs(same, other):
    """Use the same target denominator even when donor counts vary by record."""
    common = np.intersect1d(same[:, 0], other[:, 0])
    if not len(common):
        raise ValueError("no common Hb color history replay targets")
    return common, same[np.isin(same[:, 0], common)], other[np.isin(other[:, 0], common)]


def replay_codes(model, x, history, pairs):
    target, donor = pairs.T
    substitute = np.column_stack((history[donor], x[target, 6:]))
    return model.encode(substitute, "predictive").astype(np.uint8)


def score_donors(pairs, code, true_code, reference, model, ledger, targets):
    target = pairs[:, 0]
    restored = model.decode(unpack4(pack4(code), len(code)), "predictive")[:, 1]
    square = np.square(restored - reference[target]).mean(axis=1)
    same = code == true_code[target]
    by_target = pd.DataFrame(dict(target=target, mse=square, same=same)).groupby("target").mean()
    np.testing.assert_array_equal(by_target.index, targets)
    scores = parent.person_loss(ledger.iloc[targets], by_target.mse.to_numpy())
    match = parent.person_loss(ledger.iloc[targets], by_target.same.to_numpy())
    counts = pd.Series(target).value_counts()
    return scores, dict(opportunities=len(code), exact_same_codes=int(same.sum()), fraction=float(same.mean()),
                        participant_equal_fraction=float(match.mean()),
                        min_donors_per_target=int(counts.min()), max_donors_per_target=int(counts.max()))


def score_panel(name, panel, history, pairs, predictive, current_only, output):
    ledger = panel.scored
    common, same, other = common_pairs(*pairs)
    x, y = parent.normalized(panel, VISIBLE)
    true = predictive.encode(x, "predictive").astype(np.uint8)
    with np.load(parent.OUT / DIRECTION / f"{name}_packets_local.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(true, unpack4(previous["predictive"], len(ledger)))
        current = current_only.encode(x[:, 6:], "predictive").astype(np.uint8)
        np.testing.assert_array_equal(current, unpack4(previous["current_only"], len(ledger)))
    actual = predictive.decode(unpack4(pack4(true[common]), len(common)), "predictive")[:, 1]
    only = current_only.decode(unpack4(pack4(current[common]), len(common)), "predictive")[:, 1]
    outcomes = {"true_history": actual, "current_only": only, "zero": np.zeros_like(actual)}
    person = {arm: parent.person_loss(ledger.iloc[common], np.square(data - y[common]).mean(1))
              for arm, data in outcomes.items()}
    same_codes = {}
    for arm, candidates in (("same_person_nonadjacent", same), ("different_person", other)):
        code = replay_codes(predictive, x, history, candidates)
        person[arm], same_codes[arm] = score_donors(candidates, code, true, y, predictive, ledger, common)
    pd.DataFrame(person).to_csv(output / f"{name}_people_local.csv", index_label="subject")
    eligible = ledger[parent.SLOT].assign(common_donor_support=np.isin(np.arange(len(ledger)), common))
    eligible.to_csv(output / f"{name}_opportunities_local.csv", index=False)
    return dict(
        parent_planned_rows=len(panel.ledger), parent_scored_rows=len(ledger),
        common_targets=len(common), people=len(person["true_history"]), code_matches=same_codes,
        matched_target_exclusions=len(ledger) - len(common), endpoint="six_bin_hidden_shape_mse",
        hidden_mse={arm: float(values.mean()) for arm, values in person.items()},
        paired_true_history_gains={arm: parent.contrast(values, person["true_history"])
                                   for arm, values in person.items() if arm != "true_history"},
        exact_true_history_parent_words=len(true), exact_current_only_parent_words=len(current),
    )


def read_cmx_history(panel):
    # A measured clip may be a source even if it lacked its own adjacent history.
    ledger = panel.ledger.loc[panel.ledger.source_status.eq("scored")].reset_index(drop=True)
    source = parent.external.OUTPUT / parent.CMX_FILES[0]
    with np.load(source, allow_pickle=False) as pack:
        np.testing.assert_array_equal(pack["key"], ledger[["subject", "site", "clip"]].to_numpy(dtype=str))
        bins = pack["measured"][:, :, VISIBLE].reshape(-1, 6, 10).mean(axis=2, dtype=np.float64)
    return ledger, parent.completion.normalize_bins(bins)


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    summary_path = parent.OUT / "summary.json"
    if (cfg["experiment_id"] != EXPERIMENT or parent.ROOT / cfg["output"] != OUT
            or cfg["parent"] != parent.CONFIG.name or cfg["parent_summary_sha256"] != file_sha256(summary_path)):
        raise ValueError("expected the frozen Hb color history replay contract")
    summary = json.loads(summary_path.read_text())
    shape, fit, parent_identity = parent.load_contract()
    if summary["status"] != "completed" or summary["identity"] != parent_identity:
        raise ValueError("requires the exactly fitted parent representation")
    books = ("predictive_book_local.npz", "current_only_book_local.npz")
    artifacts = [f"{DIRECTION}/{name}" for name in (*books, "source_validation_packets_local.npz", "cmx_external_packets_local.npz")]
    if any(file_sha256(parent.OUT / name) != summary["files"][name] for name in artifacts):
        raise ValueError("frozen books or packets changed after parent scoring")
    identity = dict(parent=cfg["parent_summary_sha256"], contract=file_sha256(CONFIG), runner=file_sha256(__file__),
                    retained={name: summary["files"][name] for name in artifacts})
    with owner_lock(OUT), threadpool_limits(limits=1):
        terminal = OUT / "summary.json"
        replay_status = OUT / "run_status.json"
        if terminal.exists():
            if json.loads(terminal.read_text())["identity"] != identity:
                raise ValueError("retained history replay belongs to a changed identity")
            return
        atomic_json(replay_status, dict(status="running", identity=identity))
        try:
            models = []
            for name in books:
                with np.load(parent.OUT / DIRECTION / name, allow_pickle=False) as pack:
                    models.append(parent.completion.CompletionReadout.from_arrays(pack))
            ma = parent.arithmetic_panels(shape, fit)["validation"]
            cmx = parent.cmx_panel()
            ma_pair = ma_pairs(ma.scored)
            cmx_index, cmx_history = read_cmx_history(cmx)
            cmx_pair = cmx_pairs(cmx.scored, cmx_index)
            results = {
                "source_validation": score_panel("source_validation", ma, parent.normalized(ma, VISIBLE)[0][:, :6],
                                                 ma_pair, *models, OUT),
                "cmx_external": score_panel("cmx_external", cmx, cmx_history, cmx_pair, *models, OUT),
            }
            files = {file.name: file_sha256(file) for file in OUT.glob("*_local.csv")}
            atomic_json(terminal, dict(status="completed", experiment_id=EXPERIMENT, identity=identity,
                                       evaluations=results, files=files, direction=DIRECTION))
            atomic_json(replay_status, dict(status="completed", identity=identity))
            print("completed MA and CMx same-support history replay", flush=True)
        except BaseException as error:
            atomic_json(replay_status, dict(status="failed", identity=identity,
                                            error=f"{type(error).__name__}: {error}"))
            raise


if __name__ == "__main__":
    run()
