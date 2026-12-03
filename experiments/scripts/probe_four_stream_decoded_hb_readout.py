"""Check what the hard-only frozen Hb decoder offers a phase decision readout."""

import argparse

import numpy as np
import pandas as pd
import torch

from probe_four_stream_dynamics import fit_code_affine
from run_dual_component_tokenizer import owner_lock
from score_four_stream_dynamic_task_signal import PENALTY as CLASSIFIER_PENALTY, linear_task_signal
from score_four_stream_dynamics_targets import PENALTY, TARGETS, _decoder, hb_slopes, load_targets
from score_four_stream_physical_readout import descriptor_scores
import train_four_stream_dynamics as trainer
from src.foundation.four_stream_physical_readout import coarsen_slots, gather_phases
from src.utils.io import file_sha256


OUT = trainer.RUN / "decoded_hb_phase_diagnostic"
ARM, SEED, EPOCH = "physical8", 1201, 2


@torch.inference_mode()
def check_cache(parent, panel, targets, device):
    """Replay the stored, unit-scale paired Hb target using only decoder identity and IDs."""
    meta = panel[0]
    receipt = trainer.decision.a5.read(targets / "train" / "summary.json")
    archived_batch = receipt["batch_size"]
    planned = np.flatnonzero(meta.split.eq("train") & meta.task.isin(trainer.TASKS))
    # Use exact archived batch layout and a second audit with independently mixed row supports.
    last_aligned = (len(planned) // archived_batch - 1) * archived_batch
    exact = np.concatenate((planned[:archived_batch], planned[last_aligned:last_aligned + archived_batch]))
    mixed = np.sort(np.concatenate([
        np.flatnonzero(meta.split.eq("train") & meta.task.eq(task))[::20][:24] for task in trainer.TASKS
    ]))
    network = _decoder(parent, panel, device)[1]

    def verify(rows, batch, absolute):
        cache = load_targets(targets, panel, rows)["decoded_code"][..., 1:]
        words = torch.as_tensor(panel[1][rows, 2:].astype(np.int64), device=device)
        batches = []
        for start in range(0, len(rows), batch):
            chunk = words[start:start + batch]
            result = network.decode_ids({key: chunk[:, branch].flatten(0, 1)
                                         for branch, key in enumerate(("S", "O"))})
            torch.testing.assert_close(result["sum"], result["S"] + result["O"], rtol=0, atol=0)
            wave = result["sum"].reshape(len(chunk), 4, 15, 40)
            batches.append(hb_slopes(wave, torch.ones_like(wave[:, :, 0, 0])).cpu().numpy())
        live = np.concatenate(batches)
        np.testing.assert_allclose(live, cache, rtol=2e-4, atol=absolute)
        normalized_error = np.sqrt(np.mean(np.square(live - cache)) / np.mean(np.square(cache)))
        if normalized_error > 1e-3:
            raise ValueError("live hard-only decoded slope RMS discrepancy is too large for the cache replay")
        return dict(events=len(rows), batch=batch, max_abs=float(np.abs(live - cache).max()),
                    normalized_rms_error=float(normalized_error), rtolerance=2e-4, atolerance=absolute,
                    event_sha256=trainer.decision.a5.digest(meta.id.iloc[rows].to_numpy(dtype=str)))

    return {"archived_layout": verify(exact, archived_batch, absolute=2e-6),
            "different_layout": verify(mixed, 16, absolute=5e-5)}


def calibrated_hb(decoded, measured, fit, query):
    return fit_code_affine(decoded[..., 1:], measured[..., 1:], fit, query[..., 1:], center_slots=False)


def task_people(task, fit, held, name, fit_slots, held_slots, fit_order, held_order, fold):
    fit_local = fit.reset_index(drop=True)
    fit_phases, held_phases = map(coarsen_slots, (fit_slots, held_slots))
    labels = trainer.ordered.TASKS[task]
    result = []
    for modality, features in (("Hb", slice(1, 3)), ("EEG_and_Hb", slice(None))):
        for support, fit_values, held_values in (
            ("chronological", fit_phases, held_phases),
            ("phase_shuffled", gather_phases(fit_phases, fit_order), gather_phases(held_phases, held_order)),
        ):
            x = fit_values[..., features].flatten(1).numpy()
            y = held_values[..., features].flatten(1).numpy()
            margin = linear_task_signal(x, fit_local, y, labels)
            logits = torch.as_tensor(np.column_stack([np.zeros_like(margin), margin]))
            result.extend(dict(task=task, modality=modality, support=support, method=name, fold=fold, **row)
                          for row in trainer.full.curve_person_rows(logits, held, labels))
    return result


@torch.inference_mode()
def probe(parent, device):
    source = TARGETS / parent
    target_receipt = source / "train" / "summary.json"
    output = OUT / parent
    signature = dict(
        source=str(target_receipt.relative_to(trainer.ROOT)), targets_sha256=file_sha256(target_receipt),
        fixed_vector_arm=ARM, seed=SEED, epoch=EPOCH, implementation_sha256=file_sha256(__file__),
        ridge_source_sha256=file_sha256(trainer.ROOT / "experiments/scripts/score_four_stream_dynamics_targets.py"),
    )
    with owner_lock(output):
        if (output / "summary.json").exists():
            prior = trainer.decision.a5.read(output / "summary.json")
            if prior["identity"] != signature or any(
                file_sha256(output / name) != digest for name, digest in prior["files"].items()
            ):
                raise ValueError("retained decoded Hb diagnostic differs from its inputs or output")
            return output
        descriptors, decisions, physical_states = [], [], {}
        live_check = None
        for fold in range(3):
            model, panel, _, receipt = trainer.load_fit(parent, ARM, SEED, fold, device=device, epoch=EPOCH)
            physical_states[fold] = receipt["files"][f"model_epoch_{EPOCH}.pt"]
            if live_check is None:
                live_check = check_cache(parent, panel, source, device)
            panel_device = trainer.DevicePanel(panel, device)
            fit, held = trainer.split(panel[0], fold)
            for task in trainer.TASKS:
                fit_points, held_points = fit[task], held[task]
                f, h = fit_points.index.to_numpy(), held_points.index.to_numpy()
                training = load_targets(source, panel, f)
                scoring = load_targets(source, panel, h)
                fit_words, held_words = panel_device.ids[f], panel_device.ids[h]
                fit_codes, held_codes = [trainer.ordered.vectors(panel_device.books, words) for words in (fit_words, held_words)]
                fit_ridge, held_ridge = [model.physical.describe(task, codes).cpu() for codes in (fit_codes, held_codes)]
                decoded = np.concatenate((training["decoded_code"], scoring["decoded_code"]))
                calibrated = calibrated_hb(training["decoded_code"], training["measured"], fit_points, decoded)
                fit_decoded, held_decoded = calibrated.split((len(f), len(h)))
                fit_hybrid = torch.cat((fit_ridge[..., :1], fit_decoded), dim=-1)
                held_hybrid = torch.cat((held_ridge[..., :1], held_decoded), dim=-1)
                fit_order, held_order = [model.physical.phase_order(words).cpu() for words in (fit_words, held_words)]
                values = {"vector": held_ridge, "decoded_hb_affine": held_hybrid,
                          "decoded_native": scoring["decoded_native"], "flat": np.zeros_like(scoring["measured"])}
                metrics = descriptor_scores(training["measured"], fit_points, scoring["measured"], held_points,
                                            values, held_order)
                descriptors.extend(dict(fold=fold, **row) for row in metrics)
                for method, train_slots, held_slots in (
                    ("vector", fit_ridge, held_ridge),
                    ("decoded_hb_affine", fit_hybrid, held_hybrid),
                ):
                    decisions.extend(task_people(task, fit_points, held_points, method, train_slots, held_slots,
                                                 fit_order, held_order, fold))
        scores = pd.DataFrame(decisions)
        measured = pd.DataFrame(descriptors)
        labels = ["task", "modality", "support", "method"]
        score_means = scores.groupby(labels, as_index=False)[["ba", "macro_f1", "nll"]].mean()
        measured_means = measured.groupby(["task", "descriptor", "support", "method"], as_index=False)[["nmse", "rmse"]].mean()
        files = {"task_people.csv": scores, "task_summary.csv": score_means,
                 "descriptor_people.csv": measured, "descriptor_summary.csv": measured_means}
        for name, values in files.items():
            trainer.full.csv_atomic(values, output / name)
        trainer.full.json_atomic(output / "summary.json", dict(
            status="completed", identity=signature, physical_states=physical_states, hard_only_live_decoder=live_check,
            protocol="Three grouped training folds, existing EEG vector ridge + replace only Hb vectors with calibrated fixed decode.",
            fit_penalty=PENALTY, classifier_l2_penalty=CLASSIFIER_PENALTY,
            classifier_scope="Descriptor-only logistic diagnostic applied equally to both candidate feature maps.",
            files={name: file_sha256(output / name) for name in files},
        ))
    return output


def synthetic():
    n = 12
    generator = torch.Generator().manual_seed(1172)
    decoded = torch.randn(n, 4, 15, 3, generator=generator)
    measured = decoded * torch.tensor([4., 2., -3.]) + torch.tensor([7., -1., .4])
    fit = pd.DataFrame(dict(task=["wg"] * 8, dataset=["source"] * 8, subject=np.repeat(np.arange(4), 2), id=np.arange(8)))
    prediction = calibrated_hb(decoded[:8], measured[:8], fit, decoded[8:])
    assert (prediction - measured[8:, ..., 1:]).square().mean() < 1e-3
    torch.testing.assert_close(coarsen_slots(prediction).mean(2), prediction.mean(2), rtol=0, atol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="original", choices=("original", "independent"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.synthetic:
        synthetic()
        print("Paired Hb native-affine and ordered phase pooling passed.")
    else:
        print(probe(args.parent, args.device))
