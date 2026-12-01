"""Recompute hidden-shape errors from on-wire bits, installed decoders and measured bins."""

import json
import numpy as np
import pandas as pd

import fit_open_hb_color_completion as study
from fetch_open_cmx import atomic_json
from src.utils.io import file_sha256


def independent_shapes(samples):
    centered = samples - samples[..., :1]
    centered = centered - centered.mean(-1, keepdims=True)
    norm = np.sqrt(np.square(centered).mean(-1, keepdims=True))
    return centered / np.where(norm > 0, norm, 1.)


def verify():
    result = json.loads((study.OUT / 'summary.json').read_text())
    shape, fit, identity = study.load_contract()
    if result['status'] != 'completed' or result['identity'] != identity:
        raise ValueError("completed color-completion source and build identities required")
    for name, digest in result['files'].items():
        if file_sha256(study.OUT / name) != digest:
            raise ValueError(f"changed retained color-completion evidence: {name}")
    panels = dict(source_validation=study.arithmetic_panels(shape, fit)['validation'], cmx_external=study.cmx_panel())
    verified = []
    for visible, direction in enumerate(('HbO_to_HbR', 'HbR_to_HbO')):
        folder = study.OUT / direction
        for role, panel in panels.items():
            ledger = panel.scored
            target = independent_shapes(panel.samples[:, 1, :, 1 - visible])
            donors = study.held_donors(ledger)
            score = result['directions'][direction]['evaluations'][role]
            table = pd.read_csv(folder / f'{role}_people_local.csv').set_index(['method', 'subject'])
            with np.load(folder / f'{role}_packets_local.npz', allow_pickle=False) as payload:
                for arm in payload.files:
                    idx = np.flatnonzero(donors >= 0) if arm == 'held_donor' else np.arange(len(ledger))
                    book = arm if arm in ('mispaired', 'current_only') else 'predictive'
                    decoder_key = 'visible_decoders' if arm == 'visible_book' else 'predictive_decoders'
                    with np.load(folder / f'{book}_book_local.npz', allow_pickle=False) as arrays:
                        bits = np.unpackbits(payload[arm], bitorder='big')
                        if len(bits) != 8 * ((len(idx) + 1) // 2) or bits[4 * len(idx):].any():
                            raise ValueError('packet storage or terminal padding differs')
                        ids = bits[:4 * len(idx)].reshape(-1, 4) @ np.array([8, 4, 2, 1])
                        estimates = arrays[decoder_key][ids, 1]
                    frame = ledger.iloc[idx][['subject', 'record', 'episode', 'site']].copy()
                    frame['error'] = np.square(estimates - target[idx]).mean(1)
                    for key in ('site', 'episode', 'record'):
                        frame = frame.groupby([k for k in ['subject', 'record', 'episode', 'site']
                                               if k in frame.columns], as_index=False).error.mean().drop(columns=key)
                    means = frame.groupby('subject').error.mean()
                    np.testing.assert_allclose(means, table.loc[arm].loc[means.index].hidden_shape_mse, atol=1e-12)
                    np.testing.assert_allclose(means.mean(), score['hidden_shape_mse'][arm], atol=1e-12)
                    verified.append(dict(direction=direction, panel=role, arm=arm, slots=len(idx),
                                         bytes=len(payload[arm]), participants=len(means)))
    atomic_json(study.OUT / 'verification.json', dict(status='passed', summary_sha256=file_sha256(study.OUT / 'summary.json'),
                verified_files=len(result['files']), independently_decoded_slots=sum(k['slots'] for k in verified),
                decoded_panels=verified, verifier_sha256=file_sha256(__file__)))


if __name__ == '__main__':
    verify()
