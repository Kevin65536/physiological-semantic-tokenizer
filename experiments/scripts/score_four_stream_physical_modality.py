"""Remove one modality's physical logit contribution on grouped training holdouts."""

import argparse

import numpy as np
import pandas as pd
import torch

from probe_four_stream_dynamics import verify_logits
from run_dual_component_tokenizer import owner_lock
import train_four_stream_dynamics as trainer
from src.utils.io import file_sha256


ARM, EPOCH = "physical8", 2
SEEDS = (1201, 1217)
PERSON = trainer.full.PERSON
REPLAYS = trainer.RUN / "physical_readout_replay"


def keep_modalities(plain, intact):
    """Compose each causal replay from the exact held logits before and after the residual."""
    if plain.shape != intact.shape or plain.ndim != 3 or plain.shape[1:] != (2, 2):
        raise ValueError("expected paired existing reader logits for both physical branches")
    return {
        "intact": intact,
        "remove_eeg": torch.stack([plain[:, 0], intact[:, 1]], dim=1),
        "remove_hb": torch.stack([intact[:, 0], plain[:, 1]], dim=1),
        "remove_both": plain,
    }


def person_effects(plain, intact, points, task):
    variants = keep_modalities(plain, intact)
    labels = trainer.ordered.TASKS[task]
    intact_fused = intact.mean(1)
    intact_margin = intact_fused[:, 1] - intact_fused[:, 0]
    original = trainer.full.curve_person_rows(intact_fused, points, labels)
    all_records = []
    for variant, mix in variants.items():
        fusion = mix.mean(1)
        margin = fusion[:, 1] - fusion[:, 0]
        scores = trainer.full.curve_person_rows(fusion, points, labels)
        terms = points[[*PERSON, "condition"]].assign(
            intact_abs_margin=intact_margin.abs().numpy(),
            replay_abs_margin=margin.abs().numpy(),
            contribution_abs_margin=(margin - intact_margin).abs().numpy(),
        )
        for each, base in zip(scores, original, strict=True):
            mask = np.ones(len(points), dtype=bool)
            for field in PERSON:
                if each[field] != base[field]:
                    raise ValueError("physical modality controls must have the same person support")
                mask &= terms[field].eq(base[field]).to_numpy()
            means = terms.loc[mask].groupby("condition").mean(numeric_only=True).mean().to_dict()
            all_records.append(dict(
                task=task, variant=variant, **{field: base[field] for field in PERSON}, events=base["events"],
                ba=each["ba"], nll=each["nll"], macro_f1=each["macro_f1"],
                ba_decrease=base["ba"] - each["ba"], nll_increase=each["nll"] - base["nll"],
                f1_decrease=base["macro_f1"] - each["macro_f1"], **means,
            ))
    return all_records


@torch.inference_mode()
def score(device, parent):
    output = REPLAYS / parent / "modality_only"
    seeds = SEEDS if parent == "original" else (1201,)
    signature = dict(arm=ARM, epoch=EPOCH, seeds=list(seeds), implementation_sha256=file_sha256(__file__),
                     parent=parent)
    fits = {}
    for seed in seeds:
        for fold in range(3):
            base = trainer.fit_directory(parent, ARM, seed, fold)
            fit = trainer.get_receipt(base)
            fits[f"{seed}/{fold}"] = fit["files"][f"model_epoch_{EPOCH}.pt"]
    signature["fits"] = fits
    with owner_lock(output):
        owner = output / "summary.json"
        if owner.exists():
            previous = trainer.decision.a5.read(owner)
            recorded = previous["identity"].copy()
            # The original receipt predates the independent-parent CLI and retains its source commit.
            recorded.setdefault("parent", "original")
            relevant = ("arm", "epoch", "seeds", "fits", "parent")
            if any(recorded[key] != signature[key] for key in relevant) or any(
                file_sha256(output / name) != digest for name, digest in previous["files"].items()
            ):
                raise ValueError("retained modality replay must match the fitted and scored evidence")
            return output
        records = []
        for seed in seeds:
            for fold in range(3):
                model, panel, _, _ = trainer.load_fit(parent, ARM, seed, fold, device=device, epoch=EPOCH)
                active = trainer.DevicePanel(panel, device)
                _, held = trainer.split(panel[0], fold)
                folder = trainer.fit_directory(parent, ARM, seed, fold)
                for task in trainer.TASKS:
                    points = held[task]
                    rows = points.index.to_numpy()
                    intact = trainer.decision.predict(model, active, task, rows, 32)
                    verify_logits(folder, task, points, intact, EPOCH)
                    values = [active.scores(model, task, rows[start:start + 32], apply_physical=False).cpu()
                              for start in range(0, len(rows), 32)]
                    plain = torch.cat(values)
                    records.extend(dict(seed=seed, fold=fold, **row)
                                   for row in person_effects(plain, intact, points, task))
        people = pd.DataFrame(records)
        group = ["task", "variant"]
        metrics = ["ba", "nll", "macro_f1", "ba_decrease", "nll_increase", "f1_decrease",
                   "intact_abs_margin", "replay_abs_margin", "contribution_abs_margin"]
        if people.duplicated(["seed", *group, *PERSON]).any():
            raise ValueError("a reader seed must score each person in exactly one held fold")
        per_seed = people.groupby(["seed", *group], as_index=False)[metrics].mean()
        averaged = people.groupby([*group, *PERSON], as_index=False)[metrics].mean()
        grouped = averaged.groupby(group, as_index=False)[metrics].mean()
        files = {"people.csv": people, "by_seed.csv": per_seed, "mean_over_seeds.csv": grouped}
        for name, frame in files.items():
            trainer.full.csv_atomic(frame, output / name)
        trainer.full.json_atomic(owner, dict(
            status="completed", identity=signature, scope="Grouped training-person only",
            ablation="Keep the ordinary four-stream reader fixed. Remove only the specified added output residual.",
            files={name: file_sha256(output / name) for name in files},
        ))
    return output


def synthetic():
    plain = torch.tensor([[[1.0, .1], [.4, .2]], [[1., 1.1], [.4, .3]]])
    intact = plain + torch.tensor([.5, 0])
    variants = keep_modalities(plain, intact)
    torch.testing.assert_close(variants["remove_eeg"][:, 0], plain[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(variants["remove_eeg"][:, 1], intact[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(variants["remove_hb"][:, 0], intact[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(variants["remove_hb"][:, 1], plain[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(variants["remove_both"], plain, rtol=0, atol=0)
    points = pd.DataFrame(dict(dataset=["x", "x"], subject=["one", "one"], condition=["BL", "WG"]))
    effects = pd.DataFrame(person_effects(plain, intact, points, "wg"))
    assert effects.events.eq(2).all()
    np.testing.assert_allclose(effects.contribution_abs_margin, [0., .25, .25, .5], atol=1e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parent", default="original", choices=("original", "independent"))
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.synthetic:
        synthetic()
        print("Exact single-modality intervention and paired decision scoring passed.")
    else:
        print(score(args.device, args.parent))
