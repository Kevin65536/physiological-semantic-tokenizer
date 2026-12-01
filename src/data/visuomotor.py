"""Native stimulus clocks and released joystick summaries for OSF cfdsz."""

import csv
from dataclasses import dataclass
import json
import re

import h5py
import numpy as np
import pandas as pd

from .mind_aux import read_curry_events
from ..utils.io import file_sha256


@dataclass(frozen=True)
class EEGTiming:
    samples: int
    fs: float
    channels: int


def eeg_timing(path):
    text = path.read_text(encoding='latin1')
    def value(field):
        matches = re.findall(rf'^\s*{field}\s*=\s*([0-9.]+)\s*$', text, re.M)
        if len(matches) != 1:
            raise ValueError(f'ambiguous original Curry field {field}')
        return float(matches[0])
    rate = value('SampleFreqHz')
    if rate != 500 or value('SampleTimeUsec') != 1_000_000 / rate or value('NumTrials') != 1:
        raise ValueError('expected the continuous native 500 Hz Curry acquisition')
    return EEGTiming(int(value('NumSamples')), rate, int(value('NumChannels')))


def read_behavior(path):
    """Read only named scalar task fields from the released MATLAB v7.3 struct."""
    with h5py.File(path) as hdf:
        record = hdf['BEH']
        arrays = {}
        for field in ('Tag', 'Rt1', 'Rt2', 'Rt3', 'Soa'):
            refs = record[field][:]
            if refs.shape != (6, 172):
                raise ValueError('behavioral participant lacks the original six-block layout')
            rows = [np.asarray(hdf[r][()]).ravel() if r else np.array([]) for r in refs.flat]
            if any(len(row) > 1 for row in rows):
                raise ValueError('behavioral trial field is not scalar')
            arrays[field] = np.asarray([float(row[0]) if len(row) else np.nan for row in rows]).reshape(refs.shape)
    return arrays


def read_probe(path):
    """Read the numerical portion and check the two observed wavelength columns per optical path."""
    wavelengths = None
    period = None
    with path.open(encoding='cp932', errors='replace', newline='') as stream:
        for line, row in enumerate(csv.reader(stream)):
            if line > 120:
                raise ValueError('Hitachi optical header exceeds registered source layout')
            if row[:1] == ['Wave Length']:
                wavelengths = row[1:]
            if row[:1] == ['Sampling Period[s]']:
                period = float(row[1])
            if 'Mark' in row and 'PreScan' in row:
                columns = row
                break
        else:
            raise ValueError('missing native Hitachi measurement header')
    if period != .1 or wavelengths is None or columns[1:45] != wavelengths or len(wavelengths) != 44:
        raise ValueError('corresponding 22 native dual-wavelength paths are required per probe')
    bands = []
    for k, label in enumerate(wavelengths):
        match = re.fullmatch(r'CH(\d+)\(([\d.]+)\)', label)
        if not match or int(match[1]) != k // 2 + 1:
            raise ValueError('invalid Hitachi path and wavelength identity')
        bands.append(float(match[2]))
    bands = np.array(bands).reshape(22, 2)
    if not np.all((bands[:, 0] >= 670) & (bands[:, 0] < 730) & (bands[:, 1] > 800) & (bands[:, 1] < 860)):
        raise ValueError('unexpected native Hitachi wavelength pair')
    table = pd.read_csv(path, encoding='cp932', skiprows=line, usecols=[columns[0], *wavelengths, 'Mark'])
    if not np.array_equal(table[columns[0]], np.arange(1, len(table) + 1)):
        raise ValueError('record is missing original optical samples')
    out = table[wavelengths].to_numpy(dtype=np.float64).reshape(len(table), 22, 2)
    return table['Mark'].to_numpy(), out, bands


def block_events(events, tags, spec):
    start, stop = (events[events[:, 1] == code, 0] for code in (252, 253))
    if len(start) != 6 or len(stop) != 6 or np.any(start >= stop) or np.any(stop[:-1] >= start[1:]):
        raise ValueError('the six independent native block markers are incomplete')
    orientation, response = [], []
    for b, (lo, hi) in enumerate(zip(start, stop)):
        part = events[(events[:, 0] > lo) & (events[:, 0] < hi)]
        tag = part[(part[:, 1] >= 81) & (part[:, 1] <= 86)]
        answer = part[np.isin(part[:, 1], [249, 250, 251])]
        if (len(tag) != 172 or len(answer) != 172 or not np.array_equal(tag[:, 1] - 80, tags[b])
                or np.any(tag[:, 0] >= answer[:, 0]) or np.any(answer[:-1, 0] >= tag[1:, 0])):
            raise ValueError('Curry stimulus and outcome events do not match the behavioral ledger')
        orientation.append(tag[:, 0] / spec.fs)
        response.append(answer[:, 0] / spec.fs)
    return np.stack(orientation), np.stack(response)


def prior_block_clock(eeg_response, optical_marker, tags, fs=10.):
    """Follow the published next-trial marker rule within each easy/hard segment."""
    original = np.flatnonzero((optical_marker >= 1) & (optical_marker <= 6))
    if (len(original) != 2 * tags.size or not np.array_equal(optical_marker[original[::2]], tags.ravel())
            or not np.array_equal(optical_marker[original[1::2]], tags.ravel())):
        raise ValueError('optical marker pair identities differ from source targets')
    stamps = (original[::2].reshape(tags.shape) + 1) / fs
    # An optical trial's opening marker follows the preceding trial's EEG response.
    eeg_index = np.r_[0:42, 43:171]
    x = eeg_response[:, eeg_index]
    y = stamps[:, eeg_index + 1]
    stats = []
    for b in range(1, len(x)):
        training_x = x[:b].ravel()
        training_y = y[:b].ravel()
        slope, offset = np.polyfit(training_x, training_y, 1)
        residual = (y[b] - offset) / slope - x[b]
        if slope <= 0 or not np.isfinite(residual).all():
            raise ValueError('invalid earlier-block device clock')
        errors = np.abs(residual)
        stats.append(dict(block=b+1, fitting_anchors=len(training_x), next_block_anchors=len(errors),
                          slope=float(slope), offset_s=float(offset), median_signed_s=float(np.median(residual)),
                          median_abs_s=float(np.median(errors)), p95_abs_s=float(np.quantile(errors,.95)),
                          maximum_abs_s=float(errors.max()), fraction_within_200ms=float((errors <= .2).mean())))
    return stats


def load_visuomotor_pilot(folder, out, config_sha):
    receipt = json.loads((out / 'source_manifest_local.json').read_text())
    names = {'sub1.cdt.dpa', 'sub1.cdt.ceo', 'sub1.mat', 'sub1_P1.csv', 'sub1_P2.csv'}
    if (receipt['contract'] != config_sha or receipt['status'] != 'complete' or set(receipt['files']) != names
            or any(file_sha256(folder / n) != receipt['files'][n]['sha256'] for n in names)):
        raise ValueError('visuomotor pilot requires its verified five selected members')
    spec = eeg_timing(folder / 'sub1.cdt.dpa')
    beh = read_behavior(folder / 'sub1.mat')
    stimulus, response = block_events(read_curry_events(folder / 'sub1.cdt.ceo', spec), beh['Tag'], spec)
    probes = [read_probe(folder / f'sub1_P{i}.csv') for i in (1, 2)]
    if not np.array_equal(probes[0][0], probes[1][0]):
        raise ValueError('two original optical probes disagree on native timing marks')
    timing = prior_block_clock(response, probes[0][0], beh['Tag'])
    rt = beh['Rt1']
    valid = np.isfinite(rt) & (rt > 0)
    if not valid.any():
        raise ValueError('no positive independent joystick movement latency')
    def distribution(array):
        x = np.asarray(array)
        good = x[np.isfinite(x)]
        return dict(count=len(good), min=float(good.min()), median=float(np.median(good)), max=float(good.max()))
    return dict(status='completed', experiment='TK-OPEN-VISUOMOTOR-TIMING-PILOT-v1', source_files=len(names),
                source_manifest_sha256=file_sha256(out / 'source_manifest_local.json'), contract_sha256=config_sha,
                record_count=1, blocks=6, trials=int(rt.size), matching_behavior_eeg_target_ids=int(rt.size),
                matching_paired_optical_tags=int(rt.size), eeg_channels_including_auxiliaries=spec.channels,
                eeg_grid_hz=spec.fs,eeg_samples=spec.samples, optical_samples=len(probes[0][0]),optical_hz=10.,
                optical_paths=[p[1].shape[1] for p in probes],
                optical_finite_positive_fraction=[float((np.isfinite(p[1]) & (p[1]>0)).mean()) for p in probes],
                measured_wavelength_nm=[dict(low=distribution(p[2][:,0]),high=distribution(p[2][:,1])) for p in probes],
                rt1_positive=int(valid.sum()),rt1_nonpositive_or_nonfinite=int((~valid).sum()),
                movement_latency_s=distribution(rt[valid]), response_edge_duration_s=distribution(response-stimulus),
                median_abs_rt3_vs_eeg_response_s=float(np.nanmedian(np.abs(response-stimulus-beh['Rt3']))),
                prior_block_clock=timing, next_blocks_meeting_prespecified_tolerance=sum(z['p95_abs_s']<=.2 for z in timing),
                analysis_scope='one participant; native stimulus timing and hand measurement only; no EEG waveforms fitted')


def qualify_joystick_response(folder, out, formal_contract):
    """Link the release's positive numeric sentinels to original no-response events."""
    pilot = json.loads((out / 'summary_public.json').read_text())
    manifest = out / 'source_manifest_local.json'
    if file_sha256(manifest) != pilot['source_manifest_sha256']:
        raise ValueError("technical pilot no longer matches the verified manifest")
    for name, record in json.loads(manifest.read_text())['files'].items():
        if file_sha256(folder / name) != record['sha256']:
            raise ValueError("the checked visuomotor file changed")
    spec = eeg_timing(folder / 'sub1.cdt.dpa')
    events = read_curry_events(folder / 'sub1.cdt.ceo', spec)
    behavior = read_behavior(folder / 'sub1.mat')
    stimulus, response = block_events(events, behavior['Tag'], spec)
    times = behavior['Rt1']
    codes = events[np.isin(events[:, 1], (249, 250, 251)), 1].reshape(times.shape)
    valid = (codes != 249) & np.isfinite(times) & (times > 0) & (times <= 2.2)
    strata = []
    for code in (249, 250, 251):
        observed = times[codes == code]
        strata.append(dict(code=code, total=len(observed), minimum_s=float(observed.min()),
                           maximum_s=float(observed.max()), median_s=float(np.median(observed))))
    return dict(status='completed', technical_only=True, ordinary_source_people=1,
                reference_summary_sha256=file_sha256(out / 'summary_public.json'),
                future_study_contract_sha256=file_sha256(formal_contract),
                publisher_threshold_url='https://github.com/Chenguang918/visuomotor/blob/main/BEH/step1_blk2cal.m',
                total_original_trials=int(times.size), response_code_counts=strata,
                positive_numeric_rt1=int((np.isfinite(times) & (times > 0)).sum()),
                formal_observable_behavior=int(valid.sum()),
                positive_and_author_0p21_to_2p2_with_response=int((valid & (times >= .21)).sum()),
                formal_rt1_median_s=float(np.median(times[valid])),
                eeg_response_minus_stimulus_minus_behavioral_rt3_median_s=float(np.median(
                    (response - stimulus - behavior['Rt3'])[valid])),
                later_clock_p95_seconds=[p['p95_abs_s'] for p in pilot['prior_block_clock']],
                interpretation='Positive finite Rt1 is a file-level property. The later study excludes native '
                               'no-response code 249 and requires an observable joystick movement latency. '
                               'The two devices provide distinct timing definitions.')
