"""One-author-member pilot for DLR native terminal timing and optical geometry."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import yaml

from run_dual_component_tokenizer import owner_lock
from src.data import dlr_release as release
from src.utils.io import file_sha256, write_json


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "experiments/configs/physiology_semantic_tokenizer/open_dlr_alignment_v1.yaml"
OUT = ROOT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/dlr_alignment"
EEG_MEMBER = re.compile(r"^(\d{2})\.vmrk$")
OPTIC_MEMBER = re.compile(r"^Vpn(\d{2})/[^/]+\.snirf$")
DIGITIZATION_MEMBER = re.compile(r"^Vpn(\d{2})/digpts\.txt$")
ENDPOINT = "10.17605/OSF.IO/YXRKE"


def read_contract(path):
    cfg = yaml.safe_load(path.read_text())
    scope = cfg["scope"]
    source = cfg["source"]
    caps = cfg["limits"]
    if (cfg["experiment_id"] != "TK-OPEN-DLR-ALIGNMENT-v1" or (ROOT / cfg["output"]).resolve() != OUT
            or source != {
                "provider": "OSF", "project": "yxrke", "deposition_doi": ENDPOINT,
                "article_doi": "10.3389/fphys.2026.1893570", "license": "CC BY 4.0",
                "eeg": dict(download="https://osf.io/download/mr5y3/", bytes=2906500221,
                            readme="https://osf.io/download/7zwce/", readme_bytes=126),
                "nirs": dict(download="https://osf.io/download/eayc5/", bytes=99908780,
                             readme="https://osf.io/download/m7r6f/", readme_bytes=189)}
            or scope["policy"] != "author-released-public-source-metadata" or scope["raw_snirf_members"] != 1
            or scope["metadata_members"] != "native BrainVision vmrk and publisher modality readmes"
            or scope["prohibited"] != ["EEG sample payload", "optical waveform values", "demographic data",
                                       "MATLAB stimuli", "header identity or calendar fields"]
            or caps != dict(archive_directory_bytes=131072, compressed_marker_bytes=65536,
                            uncompressed_marker_bytes=262144, compressed_snirf_bytes=16777216,
                            uncompressed_snirf_bytes=67108864, metadata_lookups=6)
            or cfg["selection"]["eeg_rate_hz"] != 500 or cfg["selection"]["repeat_code"] != "S  2"):
        raise ValueError("one public optical member and metadata only")
    return cfg


def selected_members(archive, pattern):
    included = {}
    for member in archive.members:
        match = pattern.fullmatch(member.filename)
        if match is None:
            continue
        subject = match.group(1)
        if subject in included:
            raise ValueError("multiple native members for one published recording code")
        included[subject] = member.filename
    return included


def eeg_metadata(archive, subject, member, caps):
    payload, provenance = archive.member(member, caps["compressed_marker_bytes"], caps["uncompressed_marker_bytes"])
    markers, segments = release.brainvision_markers(payload)
    if any(m["code"][0] not in ("S", "R") for m in markers):
        raise ValueError("unrecognized native EEG event family")
    counts = dict(Counter(x["code"] for x in markers))
    return subject, markers, dict(segments=segments, counts=counts, member=provenance)


def _code(name):
    code = re.fullmatch(r"\s*([SR])?\s*0*(\d{1,4})\s*", name)
    if code:
        return f"{code.group(1) or 'S'} {int(code.group(2))}"
    return None


def marker_comparison(eeg, optical, eeg_hz):
    groups = optical["stimuli"]
    tests = []
    matches = {}
    for path, item in groups.items():
        code = _code(item["code"])
        overview = dict(group=path, optical_native_code=item["code"], normalized_eeg_candidate=code,
                        optical_count=len(item["onset_s"]))
        exact = np.array([(row["sample"] - 1) / eeg_hz for row in eeg if row["code"] == code])
        observed = np.array(item["onset_s"])
        overview["eeg_count"] = len(exact)
        overview["same_count"] = len(exact) == len(observed)
        if len(exact) == len(observed) and len(exact) >= 3 and np.all(np.diff(observed) > 0):
            first = exact - exact[0]
            opt_first = observed - observed[0]
            design = np.column_stack((np.ones(len(first)), first))
            origin, speed = np.linalg.lstsq(design, opt_first, rcond=None)[0]
            remaining = opt_first - (origin + speed * first)
            ppm = (speed - 1) * 1e6
            frame = optical["median_interval_s"]
            tolerance = 2.5 * frame + 1 / eeg_hz
            verified = bool(abs(ppm) <= 250 and np.max(np.abs(remaining)) <= tolerance)
            overview.update(offset_at_first_s=float(observed[0] - exact[0]), drift_ppm=float(ppm),
                            max_first_referenced_residual_s=float(np.max(np.abs(opt_first - first))),
                            max_drift_adjusted_residual_s=float(np.max(np.abs(remaining))), tolerance_s=tolerance,
                            plausible_clock_match=verified)
            if verified:
                matches.setdefault(code, []).append(path)
        tests.append(overview)
    unique = {code: paths[0] for code, paths in matches.items() if len(paths) == 1}
    return tests, unique


def plot_markers(out, eeg, groups, hz):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = [("EEG " + kind, [(x["sample"] - 1) / hz for x in eeg if x["code"] == kind])
               for kind in sorted({item["code"] for item in eeg})]
    entries.extend(("Optical " + value["code"], value["onset_s"]) for value in groups.values())
    fig, ax = plt.subplots(figsize=(10, max(3., .4 * len(entries) + 1.5)), layout="constrained")
    for i, (_, t) in enumerate(entries):
        ax.scatter(t, np.repeat(i, len(t)), marker="|", s=40)
    ax.set(yticks=list(range(len(entries))), yticklabels=[name for name, _ in entries],
           xlabel="Native seconds in each recording clock",
           title="Raw marker groups. Horizontal positions retain native origins.")
    fig.savefig(out / "marker_inventory.png", dpi=220)
    plt.close(fig)


def run(path):
    begin = time.monotonic()
    cfg = read_contract(path)
    caps, src = cfg["limits"], cfg["source"]
    with owner_lock(OUT):
        with ThreadPoolExecutor(max_workers=caps["metadata_lookups"]) as pool:
            indexed = {role: pool.submit(release.RemoteZip.open, source["download"], source["bytes"],
                                         caps["archive_directory_bytes"])
                       for role, source in ((k, src[k]) for k in ("eeg", "nirs"))}
            notices = {role: pool.submit(release.fetch_bytes, src[role]["readme"], src[role]["readme_bytes"])
                       for role in ("eeg", "nirs")}
            eeg_archive, optical_archive = (indexed[role].result() for role in ("eeg", "nirs"))
            eeg_names = selected_members(eeg_archive, EEG_MEMBER)
            optical_names = selected_members(optical_archive, OPTIC_MEMBER)
            digitization = selected_members(optical_archive, DIGITIZATION_MEMBER)
            if len(eeg_names) != 16 or len(optical_names) != 14 or set(optical_names) != set(digitization):
                raise ValueError("published raw archive roster changed")
            queued = [pool.submit(eeg_metadata, eeg_archive, subject, name, caps) for subject, name in eeg_names.items()]
            eeg, summaries = {}, {}
            for job in queued:
                subject, events, record = job.result()
                eeg[subject], summaries[subject] = events, record
            notice = {}
            for role, job in notices.items():
                content, record = job.result()
                note = content.decode("utf-8", errors="replace").lower()
                notice[role] = dict(sha256=sha256(content).hexdigest(), bytes=len(content), provenance=record)
                if role == "nirs":
                    notice[role]["explicit_raw_derivative_stimulus_difference"] = "stimuli do not correspond" in note
            common = sorted(set(eeg_names) & set(optical_names))
            eligible = [s for s in common if summaries[s]["counts"].get("S 2", 0) > 0]
            if not eligible:
                raise ValueError("no paired published native subject with requested EEG marker")
            subject = eligible[0]
        print(f"Verified archive inventories and {len(eeg)} native marker members; selected one optical participant", flush=True)
        write_json(OUT / "metadata.json", dict(eeg_archive=eeg_archive.metadata, optical_archive=optical_archive.metadata,
                                              ephys_members=summaries, notices=notice, common=common, chosen=subject))
        payload, optical_source = optical_archive.member(optical_names[subject], caps["compressed_snirf_bytes"],
                                                        caps["uncompressed_snirf_bytes"])
        optical_source["member_name_sha256"] = sha256(optical_source.pop("member").encode("ascii")).hexdigest()
        optical_source["published_subject_code"] = subject
        optical = release.inspection(payload)
        del payload
        eeg_rate = cfg["selection"]["eeg_rate_hz"]
        rows = [{"participant_code": s, **x, "seconds_in_native_eeg_clock": (x["sample"] - 1) / eeg_rate}
                for s in sorted(eeg) for x in eeg[s]]
        pd.DataFrame(rows).to_csv(OUT / "eeg_markers_redacted.csv", index=False)
        pd.DataFrame(optical["pairs"]).to_csv(OUT / "optical_pair_geometry.csv", index=False)
        tests, matches = marker_comparison(eeg[subject], optical, eeg_rate)
        paired_command = matches.get("S 2")
        group_n = {data["code"]: len(data["onset_s"]) for data in optical["stimuli"].values()}
        geometry = dict(pairs=len(optical["pairs"]), short=sum(x["short_below_15mm"] for x in optical["pairs"]),
                        wavelength_support=optical["wavelengths_nm"])
        hash_record = dict(config=file_sha256(path), implementation=file_sha256(__file__),
                           source_reader=file_sha256(release.__file__))
        output = dict(status="completed", study=cfg["experiment_id"], source_doi=ENDPOINT,
                      article_doi=src["article_doi"], license=src["license"], chosen=subject,
                      source_provenance=optical_source, optical=optical, eeg_marker_people=len(eeg),
                      raw_optical_people=len(optical_names), common_people=len(common), eligible_people=len(eligible),
                      selected_eeg_counts=summaries[subject]["counts"], optical_group_counts=group_n,
                      geometry_counts=geometry, candidate_clock_comparisons=tests, raw_code_clock_matches=matches,
                      shared_repeat_code_technical_clock_match=paired_command,
                      command_semantic_mapping_in_publisher_readme=False,
                      published_command_count=cfg["selection"]["published_blocks"] * cfg["selection"]["published_commands_per_block"],
                      waveform_values_read=False, identity=hash_record, seconds=time.monotonic() - begin)
        plot_markers(OUT, eeg[subject], optical["stimuli"], eeg_rate)
        write_json(OUT / "summary.json", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT, type=Path)
    print(run(parser.parse_args().config)["status"])
