"""Re-export frozen results with shorter subplot titles."""
import json
from pathlib import Path
import sys

import pandas as pd

root = Path.cwd()
sys.path.insert(0, str(root / "experiments/scripts"))
import train_open_hb_factorized as experiment

initial = experiment.OUTPUT
dest = Path(__file__).resolve().parent
receipt = json.loads((initial / "summary.json").read_text())
cfg, lineage = experiment.contract()
if receipt["identity"] != lineage or dest != initial / "figure_export_v2":
    raise ValueError("figure re-export source changed")
core = experiment.upstream
parent_cfg, identity, training = core.read_panel("train")
_, dev_identity, development = core.read_panel("validation")
if identity != dev_identity:
    raise ValueError("unexpected figure replay panel")
seed = core.SEEDS[0]
book = {}
for task in core.DATASETS:
    controls, checksum = experiment.predecessor_fits(parent_cfg, identity, task, training[task], seed)
    fit = experiment.read_fit(experiment.fit_path(task, seed), experiment.task_identity(
        lineage, checksum, training[task][-1], task, seed))
    book[task] = experiment.reconstruct_all(controls, fit, development[task][1])[0]
experiment.OUTPUT = dest
for task in core.DATASETS:
    orig = pd.read_csv(initial / f"{task}_cases.csv")
    meta, values, _, signature = development[task]
    if signature != receipt["development_support"][task]["wave_sha256"]:
        raise ValueError("changed figure waveform")
    chosen = {"Seeded sample": int(orig["clip"].iloc[0]), "Largest HbR excursion": int(orig["clip"].iloc[1])}
    experiment.render(task, meta, values, book[task], chosen)
experiment.write_json(dest / "source.json", dict(status="completed", source_summary_sha256=experiment.file_sha256(initial / "summary.json"),
                                                export_source_sha256=experiment.file_sha256(__file__)))
