"""Strict native adapter for the public DLR OSF YXRKE paired acquisition."""

from configparser import ConfigParser
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path
import json
import re

import h5py
import numpy as np
import yaml

from src.utils.io import file_sha256
from . import dlr_release
from .registry import get_dataset_registration, require_dataset_loader


DATASET = "dlr_osf_yxrke"
SCHEMA = "dlr_osf_yxrke_paired_public_v5"
PROJECT = Path(__file__).resolve().parents[2]
CONTRACT = PROJECT / "experiments/configs/physiology_semantic_tokenizer/open_dlr_source_v5.yaml"
OUTPUT = PROJECT / "experiments/runs/physiology_semantic_tokenizer/open_research/20261201_v5/dlr_coupling/input"
CANDIDATES = ("01", "03", "04", "05", "06", "08", "11", "14", "16", "17", "18", "19", "20")
WAVE = (760., 850.)
EEG_CHANNELS = ("F3", "Fz", "F4", "P3", "Pz", "P4")
ROLES = ("vhdr", "vmrk", "nirs", "eeg")
RATE = 500.


@dataclass(frozen=True)
class DlrRecord:
    subject: str
    eeg_values_uv: np.ndarray
    eeg_channels: tuple
    eeg_rate_hz: float
    optical_time_s: np.ndarray
    optical_intensity: np.ndarray
    optical_valid: np.ndarray
    wavelengths_nm: tuple
    pairs: tuple
    events: tuple
    blocks: tuple
    alignment: dict
    source: dict


def contract():
    cfg = yaml.safe_load(CONTRACT.read_text())
    if (cfg["experiment_id"] != "TK-OPEN-DLR-SOURCE-v5"
            or cfg["dataset"] != DATASET or PROJECT / cfg["output"] != OUTPUT
            or cfg["root"] != get_dataset_registration(DATASET).default_root
            or cfg["scope"]["split"] != "train" or tuple(cfg["scope"]["candidate_people"]) != CANDIDATES
            or tuple(cfg["scope"]["roles"]) != ROLES or cfg["scope"]["independently_ineligible"] != ["02"]
            or cfg["provider"] != "OSF" or cfg["deposition_doi"] != "10.17605/OSF.IO/YXRKE"
            or cfg["license"] != "CC BY 4.0" or cfg["article_doi"] != "10.3389/fphys.2026.1893570"
            or cfg["native"]["rate_eeg_hz"] != RATE or tuple(cfg["native"]["eeg_channels"]) != EEG_CHANNELS
            or tuple(cfg["native"]["wavelengths_nm"]) != WAVE
            or cfg["native"]["distance_short_mm"] != [5, 15] or cfg["native"]["distance_long_mm"] != [20, 45]
            or cfg["alignment"]["fit_code"] != "S 2" or cfg["alignment"]["held_code"] != "S 8"
            or cfg["alignment"]["block_start_code"] != "S 1" or cfg["alignment"]["expected_eeg_fit_counts"] != [87, 88]
            or cfg["alignment"]["expected_eeg_held_count"] != 8
            or cfg["alignment"]["drift_max_ppm"] != 250 or cfg["alignment"]["residual_optical_frames"] != 2.5
            or cfg["alignment"]["residual_max_s"] != .2):
        raise ValueError("DLR public release contract changed")
    return cfg


def native_filename(subject, role):
    if subject not in CANDIDATES or role not in ROLES:
        raise ValueError("unregistered DLR recording code or member role")
    return f"{subject}.{'snirf' if role == 'nirs' else role}"


def brainvision_header(path, marker_path, subject, eeg_bytes):
    """Validate only signal layout and the six declared scalp-channel calibrations."""
    def read(path):
        return path.read_bytes().decode("utf-8-sig", errors="strict")

    text = read(path)
    restricted = text.split("[Comment]", 1)[0]
    read_from = restricted.index("[Common Infos]")
    parser = ConfigParser(interpolation=None)
    parser.read_string(restricted[read_from:])
    file_meta, binary, channels = (parser[section] for section in ("Common Infos", "Binary Infos", "Channel Infos"))
    expected_data = native_filename(subject, "eeg")
    expected_marker = native_filename(subject, "vmrk")
    if (file_meta["DataFile"] != expected_data or file_meta["MarkerFile"] != expected_marker
            or file_meta["DataFormat"] != "BINARY" or file_meta["DataOrientation"] != "MULTIPLEXED"
            or binary["BinaryFormat"] != "IEEE_FLOAT_32" or float(file_meta["SamplingInterval"]) != 2000.):
        raise ValueError("unsupported BrainVision native data layout")
    marker = read(marker_path)
    common = marker.split("[Marker Infos]", 1)[0]
    if re.findall(r"(?m)^DataFile=(.*?)\s*$", common) != [expected_data]:
        raise ValueError("unexpected native marker-to-data link")
    count = int(file_meta["NumberOfChannels"])
    if not 32 <= count <= 40 or eeg_bytes % (count * 4):
        raise ValueError("native EEG byte and channel geometry disagree")
    rows = [channels[f"Ch{i+1}"].split(",") for i in range(count)]
    names = [row[0].casefold() for row in rows]
    indices = tuple(names.index(channel.casefold()) for channel in EEG_CHANNELS)
    if len(set(names)) != count or any(len(rows[i]) < 4 or rows[i][3] != "µV" for i in indices):
        raise ValueError("duplicate channel identity or unsupported scalp voltage unit")
    resolutions = tuple(float(rows[i][2]) for i in indices)
    if any(not 0 < value < 10 for value in resolutions):
        raise ValueError("unverified BrainVision scalp voltage resolution")
    return dict(total_channels=count, samples=eeg_bytes // (count * 4),
                indices=indices, resolutions_uv=resolutions, names=EEG_CHANNELS)


def _normalized_code(value):
    match = re.fullmatch(r"\s*([SR])?\s*0*(\d{1,4})\s*", str(value))
    return f"{match[1] or 'S'} {int(match[2])}" if match else None


def _one_group(optical, code):
    matches = [s["onset_s"] for s in optical["stimuli"].values() if _normalized_code(s["code"]) == code]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous SNIRF marker group")
    values = np.asarray(matches[0], dtype=float)
    if not np.isfinite(values).all() or np.any(np.diff(values)<=0):
        raise ValueError("duplicate or unordered native marker group")
    return values


def _fit_alignment(eeg, optical, duration, tolerance):
    """Match whole S2 trains and tolerate at most one uniquely evidenced missing anchor."""
    if len(eeg) not in (87,88) or not 87 <= len(optical) <= 92:
        raise ValueError("S2 native count outside the frozen scope")
    best = []
    index_eeg, index_optical = np.arange(len(eeg)), np.arange(len(optical))
    for amount in (len(eeg), len(eeg)-1):
        for e_take in combinations(index_eeg, amount):
            for p_start in range(len(optical)-amount+1):
                for p_stop in range(p_start+amount,min(p_start+amount+1,len(optical))+1):
                    if p_stop > len(optical):
                        continue
                    for p_take in combinations(index_optical[p_start:p_stop], amount):
                        if amount == len(eeg)-1 and len(p_take) < 87:
                            continue
                        e, p = eeg[list(e_take)], optical[list(p_take)]
                        # Endpoints provide a fast rejection before a full fit.
                        if abs((p[-1]-p[0])-(e[-1]-e[0])) > .00025*(e[-1]-e[0])+2*tolerance:
                            continue
                        diffs = p-e
                        slope = (e-e.mean()) @ diffs / np.square(e-e.mean()).sum()
                        offset = float(diffs.mean()-slope*e.mean())
                        residuals = p - (offset+(1+slope)*e)
                        if abs(slope)>250e-6 or np.abs(residuals).max()>tolerance:
                            continue
                        absent_p = np.setdiff1d(index_optical, p_take)
                        mapped_start = offset
                        mapped_end = offset+(1+slope)*duration
                        inside = (optical[absent_p] >= mapped_start-tolerance) & (optical[absent_p] <= mapped_end+tolerance)
                        missing = int(inside.sum()) + len(eeg)-amount
                        if missing > 1:
                            continue
                        candidate = (tuple(e_take), tuple(p_take), offset, float(slope), residuals, absent_p)
                        if not any(candidate[:2]==match[:2] for match in best):
                            best.append(candidate)
        if best:
            break
    if len(best) != 1:
        raise ValueError("S2 native timing lacks one unique monotonic correspondence")
    return best[0]


def aligned_events(markers, optical, eeg_samples):
    rate = float(RATE)
    duration = (eeg_samples-1)/rate
    interval = float(optical["median_interval_s"])
    if not .09 < interval < .11 or optical["interval_max_deviation_s"] > .0001:
        raise ValueError("unexpected optical sampling regularity")
    tolerance = min(2.5 * interval + 1/rate, .2)

    def electrical(code):
        return np.array([(x["sample"]-1)/rate for x in markers if x["code"]==code], dtype=float)

    def verified_group(code, claimed_count, offset, speed):
        eeg_on = electrical(code)
        opt_all = _one_group(optical, code)
        opt_kept = opt_all[(opt_all>=offset-tolerance) & (opt_all<=offset+speed*duration+tolerance)]
        if len(eeg_on) != claimed_count or len(opt_kept) != len(eeg_on):
            raise ValueError("held or block marker count differs in joint support")
        residual = opt_kept-(offset+speed*eeg_on)
        if np.abs(residual).max() > tolerance:
            raise ValueError("held stimulus clock does not reproduce with frozen S2 transform")
        return eeg_on,opt_kept,residual,len(opt_all)-len(opt_kept)

    eeg_on = electrical("S 2")
    opt_on = _one_group(optical, "S 2")
    e_take,p_take,offset,slope,residuals,absent_opt = _fit_alignment(eeg_on,opt_on,duration,tolerance)
    speed = 1+slope
    eeg_stop,opt_stop,held,held_outside = verified_group("S 8",8,offset,speed)
    eeg_start,opt_start,start_errors,start_outside = verified_group("S 1",8,offset,speed)
    if (np.any(eeg_start>=eeg_stop) or np.any(opt_start>=opt_stop)
            or np.any(eeg_start[1:]<=eeg_stop[:-1]) or np.any(opt_start[1:]<=opt_stop[:-1])):
        raise ValueError("disordered overlapping S1/S8 native block bounds")
    blocks=[dict(block=i,eeg_start_s=float(eeg_start[i]),eeg_end_s=float(eeg_stop[i]),
                 optical_start_s=float(opt_start[i]),optical_end_s=float(opt_stop[i])) for i in range(8)]
    events = []
    missing_ordinal = []
    for i,block in enumerate(blocks):
        expected_p = np.flatnonzero((opt_on>=opt_start[i]) & (opt_on<opt_stop[i]))
        for ordinal,j in enumerate(expected_p):
            if j not in p_take:
                missing_ordinal.append(dict(block=i,event=ordinal,reason="unpaired_optical_S2"))
        ordinals = {j: ordinal for ordinal,j in enumerate(expected_p)}
        for z,(e,p) in enumerate(zip(e_take,p_take,strict=True)):
            if p not in ordinals:
                continue
            if not eeg_start[i] <= eeg_on[e] < eeg_stop[i]:
                raise ValueError("native event's EEG and optical block identity disagree")
            events.append(dict(block=i,event=ordinals[p],eeg_onset_s=float(eeg_on[e]),optical_onset_s=float(opt_on[p]),
                               affine_residual_s=float(residuals[z])))
    if len(events) != len(e_take) or len(events) not in (87,88):
        raise ValueError("shared S2 event not represented in an audited native block")
    return dict(events=events,blocks=blocks,fit_eeg_count=len(eeg_on),fit_optical_count=len(opt_on),
                unmatched_optical_count=len(absent_opt),unmatched_eeg_count=len(eeg_on)-len(e_take),
                unmatched_within_block=missing_ordinal, fit_max_abs_residual_s=float(np.abs(residuals).max()),
                held_s8_max_abs_residual_s=float(np.abs(held).max()),held_s8_count=len(held),
                held_s8_outside_joint_count=held_outside,block_start_max_abs_residual_s=float(np.abs(start_errors).max()),
                block_start_outside_joint_count=start_outside, offset_s=offset, drift_ppm=float(slope*1e6),
                tolerance_s=tolerance,eeg_duration_s=duration, optical_interval_s=interval)


def pair_geometry(optical):
    if tuple(optical["wavelengths_nm"]) != WAVE:
        raise ValueError("optical released channels lack exact registered wavelengths")
    short_by_source = {}
    for p in optical["pairs"]:
        if 5 <= p["distance_mm"] < 15:
            if p["source"] in short_by_source:
                raise ValueError("more than one short detector per native source")
            short_by_source[p["source"]]=p["detector"]
    output=[]
    for pair in optical["pairs"]:
        s,d,l = pair["source"],pair["detector"],pair["distance_mm"]
        if 5 <= l < 15:
            role="short"
        elif 20 <= l <= 45:
            role="long"
        else:
            role="outside_distance"
        near=short_by_source.get(s) if role=="long" else None
        output.append(dict(source=s,detector=d,distance_mm=l,role=role,same_source_short_detector=near))
    if len(short_by_source) < 2 or sum(item["same_source_short_detector"] is not None for item in output) < 2:
        raise ValueError("missing measured same-source short and long optical support")
    return output


def qualify_subject(folder, subject, eeg_bytes):
    vhdr, vmrk, nirs = (folder / native_filename(subject, role) for role in ROLES[:-1])
    header = brainvision_header(vhdr, vmrk, subject, eeg_bytes)
    markers, segments = dlr_release.brainvision_markers(vmrk.read_bytes())
    if segments != 1 or any(marker["sample"] > header["samples"] for marker in markers):
        raise ValueError("ambiguous recording segment or event outside native EEG payload")
    optical = dlr_release.inspection(nirs.read_bytes())
    geometry = pair_geometry(optical)
    aligned = aligned_events(markers,optical,header["samples"])
    return dict(eeg=header,pairs=geometry,alignment=aligned,optical_samples=optical["samples"],
                optical_columns=optical["columns"],optical_interval_s=optical["median_interval_s"])


def read_optical(path, pairs, expected_samples, expected_interval):
    with h5py.File(path, "r") as handle:
        block = handle["nirs" if "nirs" in handle else "nirs1"]["data1"]
        time = np.asarray(block["time"],dtype=float).ravel()
        names = dlr_release._records(block,"measurementList")
        reverse={}
        for i,name in enumerate(names):
            field=block[name]
            sig=tuple(int(np.asarray(field[name]).item()) for name in ("sourceIndex","detectorIndex","wavelengthIndex"))
            reverse[sig]=i
        expected = [(p["source"],p["detector"],w) for p in pairs for w in (1,2)]
        if (set(expected) != set(reverse) or len(reverse)!=len(names) or time.shape!=(expected_samples,)
                or not np.allclose(np.diff(time),expected_interval,rtol=0,atol=.0001)):
            raise ValueError("optical data/geometry changed since frozen eligibility")
        data = np.asarray(block["dataTimeSeries"],dtype=float)
        values = data[:,[reverse[key] for key in expected]].reshape(len(time),len(pairs),2)
    good = np.isfinite(values) & (values > 0)
    return time, values, good


def load_dlr_record(project_root, subject, *, split="train"):
    """Read an admitted pseudonym from the single guarded public source manifest."""
    if split != "train" or subject not in CANDIDATES:
        raise ValueError("DLR reader only admits the declared public exploratory train cohort")
    require_dataset_loader(DATASET,"unified_native")
    cfg = contract()
    relative_receipt = OUTPUT.relative_to(PROJECT) / "source_manifest.json"
    root = Path(project_root).resolve()
    manifest = json.loads((root/relative_receipt).read_text())
    if (manifest["schema"] != SCHEMA or manifest["status"] != "completed" or manifest["split"] != "train"
            or manifest["source_contract_sha256"] != file_sha256(CONTRACT)
            or manifest["directory_sha256"] != cfg["directory_sha256"]):
        raise ValueError("DLR source manifest is incomplete, unverified or out of scope")
    entry = manifest["records"].get(subject)
    if entry is None or entry["status"] != "completed" or set(entry["members"]) != set(ROLES):
        raise ValueError("DLR record failed source qualification or has incomplete source receipts")
    data_root = root / cfg["root"]
    folder = data_root / subject
    paths={}
    for role in ROLES:
        path = folder / native_filename(subject,role)
        receipt=entry["members"][role]
        if (not path.resolve().is_relative_to(data_root.resolve())
                or path.stat().st_size != receipt["raw_bytes"] or file_sha256(path) != receipt["sha256"]):
            raise ValueError("DLR native member identity changed")
        paths[role]=path
    q=entry["qualification"]
    eeg=q["eeg"]
    raw=np.memmap(paths["eeg"],dtype="<f4",mode="r",shape=(eeg["samples"],eeg["total_channels"]))
    values=raw[:,eeg["indices"]].astype(np.float64)*np.array(eeg["resolutions_uv"])
    time, optical, good=read_optical(paths["nirs"],q["pairs"],q["optical_samples"],q["optical_interval_s"])
    timing=q["alignment"]
    return DlrRecord(subject,values,EEG_CHANNELS,RATE,time,optical,good,WAVE,tuple(q["pairs"]),
                     tuple(timing["events"]),tuple(timing["blocks"]),timing,entry["members"])
