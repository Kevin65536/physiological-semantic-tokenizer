"""Replay complete, variable-mode 42-byte optical packets against equal-size decoder inventories."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import yaml

from run_dual_component_tokenizer import owner_lock
from src.foundation.hb_budget_codec import BudgetHBCodec
from src.foundation.hb_packet_selection import candidate_packets, distortion, receive_packets, select_packets
from src.foundation.hb_short_codec import MODES, SHORT_PATHS
from src.foundation.hb_short_masked_codec import MaskedShortCodec, PACKET_BYTES
from src.utils.io import file_sha256, save_npz_atomic

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_dlr_packet_selection_v1.yaml"
RUN = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5"


def books_for(fit, mapping):
    short = BudgetHBCodec(**{key: fit["short_" + key] for key in BudgetHBCodec.__dataclass_fields__})
    books = {}
    for mode in MODES:
        residual = BudgetHBCodec(np.zeros(2, np.float32), np.ones(2, np.float32),
                                 short.coarse_basis, short.fine_basis, fit[mode + "_coarse"], fit[mode + "_fine"])
        books[mode] = MaskedShortCodec(mode, short, residual, fit["long_location"], fit["long_scale"],
                                      mapping, fit[mode + "_c"])
    return books


def replay(parent, out, policies, waves, mapping, people):
    entries = json.loads((parent / "packet_offsets.json").read_text())
    parent_bytes = (parent / "packets.bin").read_bytes()
    result = []
    for checkpoint in sorted({item["fit"] for item in entries}):
        with np.load(parent / checkpoint, allow_pickle=False) as fit:
            held = fit["held"]
            fold, seed = map(int, Path(checkpoint).stem.split("_")[1:])
            if set(people[fit["fit"]]) & set(people[held]):
                raise ValueError("frozen parent fit overlaps evaluation participants")
            books = books_for(fit, mapping)
            candidates, losses = candidate_packets(waves[held], books)
            for item in (i for i in entries if i["fit"] == checkpoint):
                start, length = item["offset"], item["size"]
                if candidates[item["mode"]].tobytes() != parent_bytes[start:start + length]:
                    raise ValueError("encoder failed to reproduce frozen parent stream")
            selected = {name: select_packets(modes, candidates, losses) for name, modes in policies.items()}
            dest = out / f"packets_{fold}_{seed}.npz"
            save_npz_atomic(dest, **selected)
            with np.load(dest, allow_pickle=False) as packets:
                for name, modes in policies.items():
                    payload = packets[name]
                    observed = receive_packets(payload, {mode: books[mode] for mode in modes})
                    full, centered = distortion(waves[held, SHORT_PATHS:], observed, fit["long_scale"])
                    np.testing.assert_array_equal(full, np.stack([losses[m] for m in modes]).min(axis=0))
                    result.append(pd.DataFrame(dict(event_row=held, person=people[held], seed=seed,
                        fold=fold, policy=name, nmse=full, centered_nmse=centered,
                        transmitted_mode=np.asarray(MODES)[payload[:, 0] >> 4])))
    events = pd.concat(result, ignore_index=True)
    if events.duplicated(["event_row", "seed", "policy"]).any() or not (
        events.groupby(["seed", "policy"]).event_row.nunique() == len(waves)
    ).all():
        raise ValueError("packet ledger does not cover every frozen clip exactly once per policy and seed")
    return events


def contrasts(person):
    rng = np.random.default_rng(61026)
    result = []
    for metric in ("nmse", "centered_nmse"):
        wide = person[metric].unstack("policy")
        draws = rng.integers(len(wide), size=(4000, len(wide)))
        for reference in ("fixed", "template", "rotated", "global", "full"):
            gain = (wide[reference] - wide["local"]).to_numpy()
            low, high = np.quantile(gain[draws].mean(axis=1), [.025, .975])
            result.append(dict(metric=metric, reference=reference, candidate="local", gain=float(gain.mean()),
                               improved=int((gain > 0).sum()), people=len(wide), low=float(low), high=float(high)))
    return result


def figure(person, choices, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    wide = person.nmse.unstack("policy")
    labels = ["fixed", "template", "rotated", "global", "full"]
    for i, ref in enumerate(labels):
        gain = wide[ref] - wide.local
        axes[0].scatter(gain, np.full(len(wide), i), s=22, alpha=.7, color="#336699")
        axes[0].scatter([gain.mean()], [i], s=48, marker="D", color="#a0354a")
    axes[0].axvline(0, ls="--", color=".4", lw=.8)
    axes[0].set(yticks=range(len(labels)), yticklabels=labels,
                xlabel="Reference minus local-policy NMSE", title="One dot per held person; diamond = mean")
    pairs = ["template", "rotated", "global", "local"]
    rates = [1 - choices.loc[name].get("independent", 0) for name in pairs]
    axes[1].barh(pairs, rates, color="#37867b")
    axes[1].set(xlim=(0, 1), xlabel="Fraction of event packets", title="How often the second book was chosen")
    fig.savefig(path, dpi=240)
    plt.close(fig)


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    parent, out = RUN / cfg["parent"], RUN / cfg["output"]
    verification = parent / "verification.json"
    checked = json.loads(verification.read_text())
    if (file_sha256(verification) != cfg["parent_verification_sha256"] or checked["status"] != "passed"
            or file_sha256(parent / "packets.bin") != checked["payload_sha256"]
            or file_sha256(parent / "summary.json") != checked["summary_sha256"]):
        raise ValueError("parent waveform scores and packets must match their verified identity")
    with owner_lock(out):
        if (out / "summary.json").exists():
            raise FileExistsError("completed packet selection already exists")
        people = pd.read_csv(parent / "support.csv", dtype={"subject": str}).subject.to_numpy()
        with np.load(parent / "prepared.npz", allow_pickle=False) as data:
            events = replay(parent, out, cfg["modes"], data["waves"], data["mapping"], people)
        events.to_csv(out / "events_local.csv", index=False)
        person = events.groupby(["policy", "person", "seed"])[["nmse", "centered_nmse"]].mean()
        person = person.groupby(level=["policy", "person"]).mean()
        choices = pd.crosstab(events.policy, events.transmitted_mode, normalize="index")
        figure(person, choices, out / "policy_comparison.png")
        parent_files = ["prepared.npz", "support.csv", "packet_offsets.json", "verification.json",
                        *sorted({row["fit"] for row in json.loads((parent / "packet_offsets.json").read_text())})]
        result = dict(status="completed", experiment_id=cfg["experiment_id"], people=len(np.unique(people)),
                      events=len(people), transmitted_packets=len(events), packet_bytes=PACKET_BYTES,
                      payload_bytes=len(events)*PACKET_BYTES, config_sha256=file_sha256(CONFIG),
                      parent_sha256={name:file_sha256(parent / name) for name in parent_files},
                      means=person.groupby("policy").mean().to_dict(orient="index"), paired=contrasts(person),
                      decisions=choices.to_dict(orient="index"), seeds=sorted(map(int, events.seed.unique())),
                      decoder_roundtrip="Every emitted payload was decoded using its header and compared to selected distortion.")
        pending = out / "summary.pending"
        pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        pending.replace(out / "summary.json")


if __name__ == "__main__":
    run()
