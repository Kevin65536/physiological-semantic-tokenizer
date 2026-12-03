"""Retrieve one registered EyeLink record and verify ocular time and coverage locally."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import zlib

import yaml

from audit_open_visuomotor_timing import _fetch, ROOT
from fetch_open_cmx import atomic_json
from run_dual_component_tokenizer import owner_lock
from src.data.dlr_release import RemoteZip
from src.data.registry import get_dataset_registration
from src.utils.io import file_sha256

CONFIG = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_visuomotor_gaze_pilot_v1.yaml"
CONTRACT_SHA = "420c265373e190ba31ff751186a41efefbd61c068c48da86eaec101716a0a8fd"


def plan():
    if file_sha256(CONFIG) != CONTRACT_SHA:
        raise ValueError("registered EyeLink technical source changed")
    cfg = yaml.safe_load(CONFIG.read_text())
    if cfg["asset"]["member"] != "sub1.edf" or cfg["experiment_id"] != "TK-OPEN-VISUOMOTOR-GAZE-PILOT-v1":
        raise ValueError("one fixed source training participant is required")
    root = ROOT / get_dataset_registration("osf_cfdsz_visuomotor").default_root / "sub1" / "eye"
    return cfg, root, ROOT / cfg["output"]


def ingest(cfg, folder, out):
    a = cfg["asset"]
    p = folder / a["member"]
    if not p.exists():
        z = RemoteZip.open(a["url"], a["bytes"], 100000, fetch=_fetch)
        if z.etag != a["etag"]:
            raise ValueError("EyeLink ZIP revision changed")
        data, receipt = z.member(a["member"], a["compressed"], a["expanded"], fetch=_fetch)
        if len(data) != a["expanded"] or zlib.crc32(data) != a["crc32"]:
            raise ValueError("pilot eye member checksum differs")
        folder.mkdir(parents=True, exist_ok=True)
        pending = p.with_suffix(".partial")
        pending.write_bytes(data)
        pending.replace(p)
    else:
        with p.open("rb") as f:
            size = 0
            crc = 0
            while chunk := f.read(1024 * 1024):
                size += len(chunk)
                crc = zlib.crc32(chunk, crc)
        if size != a["expanded"] or crc != a["crc32"]:
            raise ValueError("cached original eye member changed")
    atomic_json(
        out / "source_local.json",
        dict(
            status="complete",
            contract_sha256=CONTRACT_SHA,
            member=a["member"],
            edf_sha256=file_sha256(p),
            bytes=a["expanded"],
            crc32=a["crc32"],
        ),
    )


def convert_and_check(cfg, folder, out, *, probe=False):
    stamp = json.loads((out / "source_local.json").read_text())
    source = folder / cfg["asset"]["member"]
    tool = out / "converter_local/edf2asc"
    if (
        file_sha256(source) != stamp["edf_sha256"]
        or stamp["contract_sha256"] != CONTRACT_SHA
        or file_sha256(tool) != cfg["decoder"]["binary_sha256"]
    ):
        raise ValueError("the pinned original EDF and signed-distribution converter are required")
    with TemporaryDirectory(prefix="eyelink_", dir=out) as tmp:
        # Use identical vendor conversion for qualification and for later local replays.
        cmd = [str(tool), "-q", "-t", "-p", tmp, str(source)]
        with (out / ("converter_probe.log" if probe else "converter.log")).open("ab") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=log)
        asc = Path(tmp) / "sub1.asc"
        if not asc.is_file():
            raise ValueError("converter did not produce an ASC file for the registered member")
        if probe:
            from collections import Counter
            import re

            types = Counter()
            messages = Counter()
            numeric_widths = Counter()
            headers = []
            with asc.open(encoding="latin1") as f:
                for line in f:
                    parts = line.split()
                    if not parts:
                        continue
                    if parts[0].isdigit():
                        numeric_widths[len(parts)] += 1
                    else:
                        k = parts[0]
                        types[k] += 1
                        if k == "MSG":
                            form = [
                                "number" if re.fullmatch(r"[-+]?\d+(\.\d+)?", s) else "text" for s in parts[2:]
                            ]
                            messages[" ".join(form[:6])] += 1
                        if k in ("SAMPLES", "EVENTS") and len(headers) < 4:
                            headers.append(parts[:10])
            atomic_json(
                out / "format_probe_public.json",
                dict(
                    asc_format=types.most_common(20),
                    message_structure=messages.most_common(8),
                    numerical_columns=numeric_widths.most_common(5),
                    device_columns=headers,
                ),
            )
        else:
            from src.data.visuomotor_gaze import qualify_raw_gaze

            result = qualify_raw_gaze(asc, ROOT, cfg, stamp)
            atomic_json(out / "summary_public.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("intake", "probe", "audit"))
    stage = parser.parse_args().stage
    cfg, folder, out = plan()
    with owner_lock(out):
        if stage == "intake":
            ingest(cfg, folder, out)
        else:
            convert_and_check(cfg, folder, out, probe=stage == "probe")


if __name__ == "__main__":
    main()
