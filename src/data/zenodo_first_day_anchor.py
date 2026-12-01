"""Read exactly the registered later Zenodo acquisitions after anchor freezing."""

from collections import defaultdict
from datetime import date
import json
from pathlib import Path, PurePosixPath
import zipfile

import yaml

from src.utils.io import file_sha256
from . import zenodo_autonomic as pilot, zenodo_record_transport as transport
from .registry import require_dataset_loader


EXPERIMENT = "TK-OPEN-ZENODO-FIRST-DAY-ANCHOR-v1"
CONFIG = pilot.CONFIG.with_name("open_zenodo_first_day_anchor_v1.yaml")
OUT = transport.OUT.with_name("zenodo_first_day_anchor_v1")


def config(project):
    cfg = yaml.safe_load((project / CONFIG).read_text())
    if (cfg["experiment_id"] != EXPERIMENT or cfg["status"] != "frozen" or Path(cfg["output"]) != OUT
            or cfg["parent"] != transport.CONFIG.name or cfg["predecessor"]["archive_md5"] != pilot.ASSET["md5"]):
        raise ValueError("Named Zenodo anchor evaluation differs from the frozen later-date definition")
    return cfg


def select_future_records(entries, earlier_records):
    dates = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    subject_ids = {row["subject"] for row in earlier_records}
    if len(subject_ids) != 7 or "anonymous-01" in subject_ids:
        raise ValueError("The later-date study requires the seven non-pilot participant identities")
    for item in entries:
        path = PurePosixPath(item["path"])
        candidate_date = pilot.DATED_RECORD.fullmatch(path.parent.name)
        if candidate_date is None:
            continue
        for index, token in enumerate(path.parts[:-1]):
            who = pilot.PARTICIPANT.fullmatch(token)
            if not who or len(path.parts) != index + 3:
                continue
            subject = f"anonymous-{int(who[1]):02d}"
            if subject in subject_ids:
                cal_day = date(int(candidate_date[3]), int(candidate_date[2]), int(candidate_date[1]))
                dates[subject][cal_day][str(path.parent)].append(item)
            break

    known = {(row["subject"], row["ordinal"]): row for row in earlier_records}
    planned = []
    for subject in sorted(subject_ids):
        all_days = sorted(dates[subject].items())
        for ordinal, (day, choices) in enumerate(all_days, 1):
            folder = min(choices, key=lambda name: (pilot._natural_key(PurePosixPath(name).name), name))
            mats = [x for x in choices[folder] if PurePosixPath(x["path"]).suffix.lower() == ".mat"]
            hrs = [x for x in choices[folder] if PurePosixPath(x["path"]).name.casefold() == pilot.POLAR_HR_NAME.casefold()]
            record = dict(subject=subject, ordinal=ordinal, mat=mats[0] if len(mats) == 1 else None,
                          polar=hrs[0] if len(hrs) == 1 else None)
            if ordinal <= 2:
                if record != known[subject, ordinal]:
                    raise ValueError("Later-date order does not preserve the two previously selected dates")
            else:
                planned.append(dict(record, days_since_anchor=(day - all_days[0][0]).days))
    if len(planned) != 22 or sum(row["ordinal"] <= 5 for row in planned) != 21:
        raise ValueError("Verified central directory lacks the declared later-date opportunities")
    return planned


def plan(project):
    require_dataset_loader(pilot.DATASET, "record_transport")
    cfg = config(project)
    earlier_selection = project / transport.OUT / "selection_local.json"
    if file_sha256(earlier_selection) != cfg["predecessor"]["external_selection_sha256"]:
        raise ValueError("Predecessor's first and second dated acquisitions changed")
    _, archive, _ = pilot.plan(project)
    old = json.loads(earlier_selection.read_text())
    selected = select_future_records(pilot.central_directory(archive), old["records"])
    return archive, dict(status="selection_frozen_before_body", experiment_id=EXPERIMENT, archive_md5=archive.md5,
                        contract_sha256=file_sha256(project / CONFIG), records=selected)


class FutureArchive:
    def __init__(self, project, selection, anchors):
        self.archive, expected = plan(project)
        path = project / OUT
        selection_path = path / "selection_local.json"
        if (selection != expected or json.loads(selection_path.read_text()) != expected
                or anchors != json.loads((path / "first_day_offsets_local.json").read_text())
                or anchors["status"] != "first_day_offsets_frozen_before_body" or anchors["experiment_id"] != EXPERIMENT
                or anchors["selection_sha256"] != file_sha256(selection_path)
                or anchors["source_checkpoint_sha256"] != config(project)["predecessor"]["source_checkpoint_sha256"]):
            raise ValueError("Later-date members cannot be read before frozen selection and first-day anchors")
        self.records = tuple(expected["records"])

    def read(self, record, modality):
        if record not in self.records or modality not in {"mat", "polar"}:
            raise ValueError("Only the committed later-date MAT and Polar CSV members are eligible")
        expected = record[modality]
        if expected is None:
            return None
        with zipfile.ZipFile(self.archive.path) as archive:
            info = archive.getinfo(expected["path"])
            if (info.file_size, info.compress_size, f"{info.CRC:08x}") != (
                    expected["bytes"], expected["compressed_bytes"], expected["crc32"]):
                raise ValueError("Later-date ZIP member differs from its verified selection identity")
            with archive.open(info) as stream:
                return pilot.read_mat(stream) if modality == "mat" else pilot.read_polar_hr(stream)
