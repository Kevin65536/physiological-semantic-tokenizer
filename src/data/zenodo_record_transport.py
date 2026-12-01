"""Predeclared record-level Zenodo transport intake for the public v7 study."""

from collections import defaultdict
from datetime import date
import json
from pathlib import Path, PurePosixPath
import zipfile

from src.utils.io import file_sha256
from . import zenodo_autonomic as pilot
from .registry import require_dataset_loader


EXPERIMENT = "TK-OPEN-ZENODO-RECORD-TRANSPORT-v1"
CONFIG = pilot.CONFIG.with_name("open_zenodo_record_transport_v1.yaml")
OUT = Path("experiments/runs/physiology_semantic_tokenizer/open_research/20261202_v7/zenodo_record_transport_v1")


def select_transport_records(entries):
    """Lock the fourteen named acquisitions without consulting any member body."""
    first = pilot.select_first_record(entries)
    if first.status != "selected":
        raise ValueError("external transport requires the identifiable technical pilot exclusion")
    pilot_id = next(int(match[1]) for token in PurePosixPath(first.directory).parts
                    if (match := pilot.PARTICIPANT.fullmatch(token)))
    days = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for item in entries:
        path = PurePosixPath(item["path"])
        for index, token in enumerate(path.parts[:-1]):
            participant = pilot.PARTICIPANT.fullmatch(token)
            if participant is None or len(path.parts) != index + 3:
                continue
            participant_id = int(participant[1])
            documented = pilot.DATED_RECORD.fullmatch(path.parent.name)
            if participant_id != pilot_id and documented is not None:
                stamp = date(int(documented[3]), int(documented[2]), int(documented[1]))
                days[participant_id][stamp][str(path.parent)].append(item)
            break
    if len(days) != 7 or any(len(day_set) < 2 for day_set in days.values()):
        raise ValueError("archive index does not provide the planned seven people and distinct dates")
    records = []
    for participant, calendar in sorted(days.items()):
        for ordinal, (_, candidates) in enumerate(sorted(calendar.items())[:2], 1):
            folder = min(candidates, key=lambda path: (pilot._natural_key(PurePosixPath(path).name), path))
            files = candidates[folder]
            mats = [x for x in files if PurePosixPath(x["path"]).suffix.lower() == ".mat"]
            polar = [x for x in files if PurePosixPath(x["path"]).name.casefold() == pilot.POLAR_HR_NAME.casefold()]
            records.append(dict(subject=f"anonymous-{participant:02d}", ordinal=ordinal,
                                mat=mats[0] if len(mats) == 1 else None,
                                polar=polar[0] if len(polar) == 1 else None))
    return records


def selection_receipt(project):
    """Verify the full archive and return its index-only planned selection."""
    project = Path(project).resolve()
    require_dataset_loader(pilot.DATASET, "record_transport")
    _, archive, _ = pilot.plan(project)
    return archive, dict(experiment_id=EXPERIMENT, contract_sha256=file_sha256(project / CONFIG),
                         archive_md5=archive.md5, records=select_transport_records(pilot.central_directory(archive)))


class SelectedTransportFiles:
    """Open only the committed source members after source-only model fitting."""

    def __init__(self, project, checkpoint, selection):
        project = Path(project).resolve()
        out = project / OUT
        self.archive, expected = selection_receipt(project)
        receipt_file = out / "selection_local.json"
        if (selection != expected or json.loads(receipt_file.read_text()) != expected
                or checkpoint != json.loads((out / "source_checkpoint_local.json").read_text())
                or checkpoint["status"] != "source_frozen_before_external" or checkpoint["experiment_id"] != EXPERIMENT
                or checkpoint["selection_sha256"] != file_sha256(receipt_file)
                or checkpoint["contract_sha256"] != expected["contract_sha256"]):
            raise ValueError("External data access needs the completed source checkpoint and exact pre-read selection")
        self.records = tuple(dict(record) for record in expected["records"])

    def read(self, record, modality):
        if record not in self.records or modality not in {"mat", "polar"}:
            raise ValueError("request outside the declared raw MAT and Polar files")
        member = record[modality]
        if member is None:
            return None
        with zipfile.ZipFile(self.archive.path) as stream:
            info = stream.getinfo(member["path"])
            if (info.file_size, info.compress_size, f"{info.CRC:08x}") != (
                    member["bytes"], member["compressed_bytes"], member["crc32"]):
                raise ValueError("Selected ZIP member changed since the verified source intake")
            with stream.open(info) as body:
                return pilot.read_mat(body) if modality == "mat" else pilot.read_polar_hr(body)
