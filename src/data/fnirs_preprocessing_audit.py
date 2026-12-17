"""Paired public fNIRS audit helpers shared by the two preprocessing experiments."""
from itertools import combinations

import numpy as np

from .homer2_preprocessing import bandpass_fnirs
from .unified_physiology import preprocess_fnirs_record

PAIRS = list(combinations(range(4), 2))


def finish(x, rate):
    filtered, info = bandpass_fnirs(x.reshape(len(x), -1), sample_rate_hz=rate)
    if info['status'] != 'applied':
        raise ValueError(info)
    out, _ = preprocess_fnirs_record(filtered, sample_rate_hz=rate,
                                     native_contract={}, output_coordinate='measurement')
    return out.reshape(len(out), -1, 2)


def corr(x, y):
    a, b = x - x.mean(0), y - y.mean(0)
    return (a*b).mean(0) / (a.std(0)*b.std(0))


def select(c, records, smoke):
    groups = []
    for (ds, subjects), name in zip(c['subjects'].items(), c['records'], strict=True):
        for subject in subjects[:1] if smoke else subjects:
            rows = [r for r in records if r.dataset_id == ds and r.canonical_subject_id == subject]
            if ds == 'visual_cognitive_motivation':
                rows = sorted((r for r in rows if 'Probe' in r.record_id and
                               not (subject == 'S06' and 'Part1' in r.record_id)), key=lambda r:r.record_id)[:2]
                if (len(rows) != 2 or not rows[0].record_id.endswith('Probe1')
                        or rows[1].record_id != rows[0].record_id[:-1] + '2'):
                    raise ValueError((ds, subject, 'probe pair missing'))
            else:
                rows = [r for r in rows if r.record_id == name]
                if len(rows) != 1:
                    raise ValueError((ds, subject, name, 'missing or duplicate record'))
            groups.append((c, ds, subject, rows))
    return groups


def distances(x, scale):
    # Equal numbers of subjects: W1 is mean absolute difference of sorted observations.
    s = np.sort(x, axis=-2)
    return np.stack([np.abs(s[..., i, :, :] - s[..., j, :, :]).mean(-2)/scale
                     for i,j in PAIRS], axis=-2)


def holm(p):
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out
