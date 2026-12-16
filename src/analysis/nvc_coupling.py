"""Array-only Stage 0 NVC estimators. Positive lag pairs EEG[t] with Hb[t+lag]."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal, stats
from scipy.ndimage import gaussian_filter1d

from src.inference.neurovascular_smc import double_gamma_hrf
from src.inference.observation_baselines import ridge_fit, ridge_predict

Array = NDArray[np.float64]
RNG = np.random.Generator | int | None


def _rng(seed: RNG) -> np.random.Generator:
    return np.random.default_rng(0 if seed is None else seed)


def decompose_hb_color_axes(hbo: ArrayLike, hbr: ArrayLike) -> tuple[Array, Array]:
    """Orthonormal color rotation on jointly finite samples (NaN elsewhere)."""
    a, b = np.asarray(hbo, float), np.asarray(hbr, float)
    if a.shape != b.shape:
        raise ValueError("HbO and HbR must share support")
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(valid, a, np.nan), np.where(valid, b, np.nan)
    return (a - b) / np.sqrt(2), (a + b) / np.sqrt(2)


def separate_evoked_induced(trials: ArrayLike) -> tuple[Array, Array]:
    """Finite condition mean over trial axis 0, and trial-shaped residuals."""
    x = np.asarray(trials, float)
    if x.ndim < 2 or not len(x):
        raise ValueError("expected trials by time with optional channel axes")
    valid = np.isfinite(x)
    n = valid.sum(axis=0)
    mean = np.divide(np.where(valid, x, 0).sum(axis=0), n,
                     out=np.full(x.shape[1:], np.nan), where=n > 0)
    return mean, np.where(valid, x, np.nan) - mean


def canonical_double_gamma_hrf(fs_hz: float, duration_s: float = 24.0) -> tuple[Array, Array]:
    """SPM-style gamma(6,1) - gamma(16,1)/6; unit discrete mass and zero-DC time derivative."""
    if not np.isfinite([fs_hz, duration_s]).all() or fs_hz <= 0 or duration_s * fs_hz < 3:
        raise ValueError("HRF requires a positive rate and at least three samples")
    h = double_gamma_hrf(fs_hz, duration_s, peak_delay_s=5, undershoot_delay_s=15,
                         undershoot_dispersion_s=1, undershoot_scale=1/6).astype(float)
    if h.sum() <= 0:
        raise ValueError("HRF has no resolvable positive mass")
    h /= h.sum()
    derivative = np.gradient(h) * fs_hz
    return h, derivative - derivative.mean()


def bh_fdr(p_values: ArrayLike) -> Array:
    """BH-adjusted q-values over finite hypotheses, restoring shape and NaNs."""
    p = np.asarray(p_values, float)
    use = ~np.isnan(p)
    if np.any((p[use] < 0) | (p[use] > 1)):
        raise ValueError("p-values must lie in [0,1]")
    q = np.full(p.shape, np.nan)
    if use.any():
        q[use] = stats.false_discovery_control(p[use], method="bh")
    return q


def _sample_steps(values: ArrayLike, fs_hz: float) -> NDArray[np.int64]:
    x = np.asarray(values, float) * fs_hz
    if (not np.isfinite(fs_hz) or fs_hz <= 0 or x.ndim != 1 or not x.size
            or not np.isfinite(x).all() or not np.allclose(x, np.rint(x), rtol=0, atol=1e-8)
            or len(np.unique(np.rint(x))) != len(x)):
        raise ValueError("lags must be distinct points on the sample grid")
    return np.rint(x).astype(np.int64)


def _lag_pair(x: np.ndarray, y: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Aligned views, time on the last axis."""
    if lag > 0:
        return x[..., :-lag], y[..., lag:]
    if lag < 0:
        return x[..., -lag:], y[..., :lag]
    return x, y


def _correlations(x: Array, y: Array) -> Array:
    """Pairwise-complete Pearson along the last axis, NaN for undefined rows."""
    valid = np.isfinite(x) & np.isfinite(y)
    n = valid.sum(axis=-1, keepdims=True)
    x, y = np.where(valid, x, 0), np.where(valid, y, 0)
    x = np.where(valid, x - x.sum(axis=-1, keepdims=True) / np.maximum(n, 1), 0)
    y = np.where(valid, y - y.sum(axis=-1, keepdims=True) / np.maximum(n, 1), 0)
    denom = np.sqrt((x*x).sum(axis=-1) * (y*y).sum(axis=-1))
    return np.divide((x*y).sum(axis=-1), denom, out=np.full(denom.shape, np.nan),
                     where=(n[..., 0] >= 3) & (denom > 0))


def compute_lagged_xcorr(eeg_env: ArrayLike, hb_sig: ArrayLike, fs_hz: float,
                         lag_min_s: float = -8.0, lag_max_s: float = 12.0,
                         step_s: float = 0.5, mask: ArrayLike | None = None) -> dict:
    """Mean of finite within-trial Pearson r; accepts one trace or trial × time.

    The optional common support mask applies to each modality before shifting.
    An unresolvable lag is NaN. A peak tie selects the first point on the grid.
    """
    x, y = np.asarray(eeg_env, float), np.asarray(hb_sig, float)
    if x.shape != y.shape or x.ndim not in (1, 2) or not x.size:
        raise ValueError("expected paired traces or trials by time")
    if mask is not None:
        keep = np.broadcast_to(np.asarray(mask, bool), x.shape)
        x, y = np.where(keep, x, np.nan), np.where(keep, y, np.nan)
    if step_s <= 0 or lag_max_s < lag_min_s:
        raise ValueError("invalid lag range")
    grid = np.arange(lag_min_s, lag_max_s + step_s * 1e-8, step_s)
    steps = _sample_steps(grid, fs_hz)
    if not np.isclose(grid[-1], lag_max_s):
        raise ValueError("lag range must comprise whole steps")

    def score(k: int) -> tuple[float, int]:
        r = _correlations(*_lag_pair(x, y, k))
        vals = r[np.isfinite(r)]
        return (float(vals.mean()) if vals.size else np.nan, vals.size)

    scores = [score(k) for k in steps]
    curve = np.array([r for r, _ in scores])
    best = np.nanargmax(abs(curve)) if np.isfinite(curve).any() else None
    peak = float(curve[best]) if best is not None else np.nan
    return dict(lags_s=grid, correlation=curve, valid_trials=np.array([n for _, n in scores]),
                peak_signed_r=peak, peak_abs_r=abs(peak),
                peak_lag_s=float(grid[best]) if best is not None else np.nan, zero_lag_r=score(0)[0])


def _panel(x: ArrayLike, y: ArrayLike) -> tuple[Array, Array]:
    a, b = np.asarray(x, float), np.asarray(y, float)
    if a.ndim == 2:
        a = a[..., None]
    if b.ndim == 2:
        b = b[..., None]
    if (a.ndim != 3 or b.ndim != 3 or a.shape[:2] != b.shape[:2] or not a.size
            or not b.size or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected finite complete aligned trials by time by feature")
    return a, b


def _blocks(groups: ArrayLike, n: int, conditions: ArrayLike | None) -> tuple[np.ndarray, list[np.ndarray]]:
    """CV group labels and exchangeable single-condition donor blocks."""
    g = np.asarray(groups)
    c = np.zeros(n, int) if conditions is None else np.asarray(conditions)
    if g.shape != (n,) or c.shape != (n,):
        raise ValueError("one group and condition label required per trial")
    blocks = []
    for label in np.unique(g):
        members = np.flatnonzero(g == label)
        blocks.extend(members[c[members] == cond] for cond in np.unique(c[members]))
    if sum(map(len, blocks)) != n or any(len(block) < 2 for block in blocks):
        raise ValueError("donor swaps require at least two trials per subject/condition")
    return g, blocks


def _swap(blocks: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    indices = np.arange(sum(map(len, blocks)))
    for members in blocks:
        donor = rng.permutation(members)
        while np.any(donor == members):
            donor = rng.permutation(members)
        indices[members] = donor
    return indices


def _folds(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    if len(np.unique(groups)) < 2:
        raise ValueError("at least two independent CV groups required")
    return [(groups != label, groups == label) for label in np.unique(groups)]


def _embed(x: Array, times: np.ndarray, lags: np.ndarray) -> Array:
    return np.concatenate([x[:, times - k] for k in lags], axis=-1)


def _pvalue(score: float, null: ArrayLike) -> float:
    values = np.asarray(null, float)
    if not len(values):
        raise ValueError("at least one null replicate required")
    if not np.isfinite(score) or not np.isfinite(values).all():
        return np.nan
    return float((1 + np.count_nonzero(values >= score)) / (1 + len(values)))


def evaluate_eeg_informed_fir_ridge(eeg_trials: ArrayLike, hb_trials: ArrayLike,
                                    fs_hz: float, lag_grid_s: ArrayLike, ar_lags: ArrayLike,
                                    groups: ArrayLike, rng: RNG, n_donor_perms: int = 20,
                                    *, conditions: ArrayLike | None = None, ridge: float = 0.01) -> dict:
    """Leave-one-subject-out, one-step prediction of a scalar Hb trace.

    AR uses observed past Hb (lags in samples). EEG lags are in seconds. Return
    equal-subject mean R² (held-subject variance) and RMSE/training Hb SD.
    Each donor replicate permutes whole EEG trials and refits all folds.
    Supply condition labels when a subject contributes multiple conditions.
    """
    eeg, hb = _panel(eeg_trials, hb_trials)
    e, a = _sample_steps(lag_grid_s, fs_hz), _sample_steps(ar_lags, 1)
    if hb.shape[2] != 1 or min(e) < 0 or min(a) < 1 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("FIR needs scalar Hb, nonnegative EEG delays, positive AR delays and ridge")
    groups, blocks = _blocks(groups, len(hb), conditions)
    folds = _folds(groups)
    times = np.arange(max(max(e), max(a)), hb.shape[1])
    if len(times) < 3:
        raise ValueError("insufficient common lag support")
    history, features = _embed(hb, times, a), _embed(eeg, times, e)
    target = hb[:, times, 0]

    def score(design: Array) -> dict:
        results = []
        for train, test in folds:
            y, truth = target[train].ravel(), target[test].ravel()
            if y.std() == 0 or truth.var() == 0:
                raise ValueError("constant Hb target within scoring or training fold")
            model = ridge_fit(design[train].reshape(-1, design.shape[-1]), y, ridge)
            pred = ridge_predict(model, design[test].reshape(-1, design.shape[-1]))
            mse = np.square(pred - truth).mean()
            results.append((1 - mse / truth.var(), np.sqrt(mse) / y.std()))
        r2, nrmse = np.mean(results, axis=0)
        return dict(r2=float(r2), nrmse=float(nrmse), subject_r2=[r for r, _ in results])

    gen = _rng(rng)
    ar = score(history)
    paired = score(np.concatenate((history, features), axis=-1))
    donors = [score(np.concatenate((history, features[_swap(blocks, gen)]), axis=-1))
              for _ in range(n_donor_perms)]
    donor_r2 = [s["r2"] for s in donors]
    p = _pvalue(paired["r2"], donor_r2)
    donor = {k: float(np.mean([s[k] for s in donors])) for k in ("r2", "nrmse")}
    return dict(ar=ar, paired=paired, donor=donor, groups=np.unique(groups),
                delta_r2_vs_ar=paired["r2"] - ar["r2"], delta_r2_vs_donor=paired["r2"] - donor["r2"],
                permutation_p=p, n_perms=n_donor_perms)


def evaluate_tcca(eeg_trials: ArrayLike, hb_trials: ArrayLike, lag_indices: Sequence[int],
                  n_components: int = 3, reg: float = 1e-2, rng: RNG = None, n_perms: int = 20,
                  *, groups: ArrayLike | None = None, conditions: ArrayLike | None = None) -> dict:
    """Train-only standardized ridge-whitened CCA; mean held-out r per component.

    Pass subject groups for LOSO. Without groups, two disjoint sets of trials
    are held out in turn (single exchangeable population). The first canonical
    correlation is tested against two separately refitted temporal nulls.
    """
    eeg, hb = _panel(eeg_trials, hb_trials)
    lags = _sample_steps(lag_indices, 1)
    times = np.arange(max(0, max(lags)), hb.shape[1] + min(0, min(lags)))
    if len(times) < 3 or not np.isfinite(reg) or reg <= 0 or n_components < 1:
        raise ValueError("insufficient tCCA support or invalid regularization/components")
    labels = np.arange(len(eeg)) % 2 if groups is None else groups
    labels, blocks = _blocks(labels, len(eeg), conditions)
    folds = _folds(labels)
    targets = hb[:, times]
    k = min(n_components, eeg.shape[2] * len(lags), hb.shape[2])

    def whiten(z: Array) -> Array:
        w, v = np.linalg.eigh(z.T @ z / len(z))
        return (v / np.sqrt(np.maximum(w, 0) + reg)) @ v.T

    def scores(x: Array) -> Array:
        features = _embed(x, times, lags)
        rs = []
        for train, test in folds:
            a = features[train].reshape(-1, features.shape[-1])
            b = targets[train].reshape(-1, hb.shape[-1])
            am, bm = a.mean(0), b.mean(0)
            ax, bx = np.maximum(a.std(0), 1e-8), np.maximum(b.std(0), 1e-8)
            a, b = (a-am)/ax, (b-bm)/bx
            wa, wb = whiten(a), whiten(b)
            u, _, vt = np.linalg.svd(wa @ (a.T @ b / len(a)) @ wb, full_matrices=False)
            xp = ((features[test] - am)/ax) @ (wa @ u[:, :k])
            yp = ((targets[test] - bm)/bx) @ (wb @ vt[:k].T)
            rs.append(_correlations(xp.reshape(-1, k).T, yp.reshape(-1, k).T))
        return np.asarray(rs)

    gen = _rng(rng)
    held = scores(eeg)
    donor, shift = [], []
    for _ in range(n_perms):
        donor.append(scores(eeg[_swap(blocks, gen)])[:, 0].mean())
        offsets = gen.integers(1, eeg.shape[1], size=(len(eeg), 1))
        idx = (np.arange(eeg.shape[1]) - offsets) % eeg.shape[1]
        shift.append(scores(eeg[np.arange(len(eeg))[:, None], idx])[:, 0].mean())
    means = held.mean(0)
    pd, ps = _pvalue(means[0], donor), _pvalue(means[0], shift)
    return dict(canonical_correlations=means, held_out_correlations=held, groups=np.unique(labels),
                donor_p=pd, circular_shift_p=ps, permutation_p=float(np.maximum(pd, ps)), n_perms=n_perms)


def compute_network_correspondence(eeg_conn: ArrayLike, hb_conn: ArrayLike,
                                   rng: RNG = None, n_perms: int = 200) -> dict:
    """Two-sided Spearman Mantel test on finite symmetric matched-node matrices."""
    x, y = np.asarray(eeg_conn, float), np.asarray(hb_conn, float)
    if (x.ndim != 2 or x.shape != y.shape or x.shape[0] != x.shape[1] or len(x) < 3
            or not np.allclose(x, x.T, equal_nan=True) or not np.allclose(y, y.T, equal_nan=True)):
        raise ValueError("expected two symmetric matrices on identical ordered nodes")
    i, j = np.triu_indices(len(x), 1)
    if not np.isfinite([x[i, j], y[i, j]]).all():
        raise ValueError("select complete matched nodes before permutation")
    rx = stats.rankdata(x[i, j])
    ranked = np.zeros_like(y)
    ranked[i, j] = ranked[j, i] = stats.rankdata(y[i, j])
    r = float(_correlations(rx, ranked[i, j]))
    gen = _rng(rng)
    null = []
    for _ in range(n_perms):
        perm = gen.permutation(len(x))
        null.append(abs(_correlations(rx, ranked[perm[i], perm[j]])))
    return dict(spearman_r=r, permutation_p=_pvalue(abs(r), null), n_nodes=len(x), n_edges=len(i))


def summarize_within_vs_between_subject(subject_ids: ArrayLike, eeg_amp: ArrayLike, hb_amp: ArrayLike,
                                        within_r_per_subject: Mapping | ArrayLike) -> dict:
    """Correlate paired subject mean amplitudes; report within-subject r separately.

    Within-subject r may be keyed by ID or aligned to sorted unique IDs.
    """
    ids, x, y = np.asarray(subject_ids), np.asarray(eeg_amp, float), np.asarray(hb_amp, float)
    if ids.ndim != 1 or x.shape != ids.shape or y.shape != ids.shape:
        raise ValueError("expected one subject ID and paired amplitudes per observation")
    subjects = np.unique(ids)
    within = ([within_r_per_subject[s] for s in subjects] if isinstance(within_r_per_subject, Mapping)
              else within_r_per_subject)
    within = np.asarray(within, float)
    if within.shape != subjects.shape:
        raise ValueError("need one within-subject r per subject")
    mean_x, mean_y = [], []
    for s in subjects:
        use = (ids == s) & np.isfinite(x) & np.isfinite(y)
        mean_x.append(x[use].mean() if use.any() else np.nan)
        mean_y.append(y[use].mean() if use.any() else np.nan)
    finite = within[np.isfinite(within)]
    return dict(subjects=subjects, within_r=within, within_median=float(np.median(finite)) if finite.size else np.nan,
                between_subject_r=float(_correlations(np.asarray(mean_x), np.asarray(mean_y))),
                between_n=int(np.isfinite(mean_x).sum()))


def compute_nvc_preservation_metrics(raw_profile: Mapping, model_profile: Mapping) -> dict:
    """Compare lagged-xcorr profiles on shared finite lags in physical seconds."""
    grid, other = np.asarray(raw_profile["lags_s"]), np.asarray(model_profile["lags_s"])
    x, y = np.asarray(raw_profile["correlation"], float), np.asarray(model_profile["correlation"], float)
    if (grid.ndim != 1 or grid.shape != x.shape or y.shape != x.shape or not np.array_equal(grid, other)
            or not np.isfinite(grid).all()):
        raise ValueError("profiles require identical physical lag grids")
    use = np.isfinite(x) & np.isfinite(y)
    x, y, grid = x[use], y[use], grid[use]
    if not len(x):
        raise ValueError("no shared finite lag support")
    a, b = np.argmax(abs(x)), np.argmax(abs(y))
    return dict(profile_pearson=float(_correlations(x, y)),
                profile_spearman=float(_correlations(stats.rankdata(x), stats.rankdata(y))),
                peak_lag_drift_s=float(abs(grid[a] - grid[b])), sign_agreement=float((np.sign(x) == np.sign(y)).mean()),
                amplitude_attenuation_ratio=float(abs(y[b] / x[a])) if x[a] else np.nan, n_lags=len(x))


def compute_lagged_discrete_mi(eeg_tokens: ArrayLike, hb_tokens: ArrayLike, lag_steps: Sequence[int],
                               rng: RNG = None, n_donor_perms: int = 20, *,
                               groups: ArrayLike | None = None, conditions: ArrayLike | None = None,
                               randomization_test: bool = False) -> dict:
    """Plug-in MI (bits) minus mean matched donor MI, separately at each lag.

    Supply trial × time integer IDs in each independent vocabulary. Counts use
    only observed pairs. The maximum-MI test includes lag selection in its null.
    """
    x, y = np.asarray(eeg_tokens), np.asarray(hb_tokens)
    lags = _sample_steps(lag_steps, 1)
    if (x.ndim != 2 or x.shape != y.shape or x.dtype.kind not in "iu" or y.dtype.kind not in "iu"
            or np.any(x < 0) or np.any(y < 0) or np.any(abs(lags) >= x.shape[1])):
        raise ValueError("expected aligned nonnegative integer token trials and supported lags")
    _, blocks = _blocks(np.zeros(len(x)) if groups is None else groups, len(x), conditions)
    _, x = np.unique(x, return_inverse=True)
    _, y = np.unique(y, return_inverse=True)
    shape = np.shape(eeg_tokens)
    x, y = x.reshape(shape), y.reshape(shape)
    ny = int(y.max()) + 1

    def entropy(counts: np.ndarray) -> float:
        p = counts[counts > 0] / counts.sum()
        return float(-p @ np.log2(p))

    margins, target_h = [], []
    for lag in lags:
        a, b = _lag_pair(x, y, lag)
        target_h.append(entropy(np.bincount(b.ravel())))
        margins.append(entropy(np.bincount(a.ravel())) + target_h[-1])

    def curve(source: np.ndarray) -> Array:
        mi = []
        for lag, marginal in zip(lags, margins):
            a, b = _lag_pair(source, y, lag)
            _, counts = np.unique(a * ny + b, return_counts=True)
            mi.append(marginal - entropy(counts))
        return np.array(mi)

    gen = _rng(rng)
    mi = curve(x)
    if n_donor_perms < 1:
        raise ValueError("at least one donor permutation required")
    null = np.array([curve(x[_swap(blocks, gen)]) for _ in range(n_donor_perms)])
    result = dict(lag_steps=lags, mi_bits=mi, conditional_entropy_bits=target_h - mi,
                  donor_mean_bits=null.mean(0), excess_mi_bits=mi - null.mean(0),
                  permutation_p=_pvalue(mi.max(), null.max(axis=1)))
    if randomization_test:
        # Nonself donors estimate the surrogate baseline. Inference must sample
        # the exchangeability group, including its identity even for a two-trial block.
        peaks = []
        for _ in range(n_donor_perms):
            index = np.arange(len(x))
            for block in blocks:
                index[block] = gen.permutation(block)
            peaks.append(curve(x[index]).max())
        result['randomization_p'] = _pvalue(mi.max() - 1e-12, peaks)
    return result


_GATE_METRICS = {
    "univariate_raw_increment": ("raw_gain",),
    "donor_AR_common_EOG_controls": ("donor_gain", "ar_gain", "common_adjusted_gain", "eog_adjusted_gain"),
    "held_subject_replication": ("replication_gain",),
    "physiological_attribution": ("attribution_score",),
}


def evaluate_novel_pattern_gates(metrics_dict: Mapping, thresholds: Mapping) -> dict:
    """All prespecified higher-is-better margins must strictly exceed threshold.

    Missing/nonfinite evidence fails its gate. The attribution score is an
    externally supplied assessment, never inferred from reconstruction fidelity.
    """
    gates = {}
    for gate, names in _GATE_METRICS.items():
        failed = []
        for name in names:
            value, cut = metrics_dict.get(name), thresholds.get(name)
            if value is None or cut is None or not np.isfinite([value, cut]).all() or value <= cut:
                failed.append(name)
        gates[gate] = dict(passed=not failed, failed_metrics=failed)
    passed = all(g["passed"] for g in gates.values())
    return dict(gates=gates, passed=passed, interpretation="coupling-relevant candidate" if passed else "exploratory")


def generate_synthetic_nvc_panel(seed: int, n_subjects: int = 6, n_trials: int = 24,
                                 duration_s: float = 30., fs_hz: float = 10., true_lag_s: float = 4.,
                                 coupling_sign: float = -1., systemic_common_mode_amp: float = 0.5) -> dict:
    """One condition, n_trials per subject, six matched sites. Hb last axis is HbO,HbR.

    Stationary smooth EEG log-alpha envelopes drive a causal double-gamma response
    dilated to peak at true_lag_s. Pre-window simulated history avoids edge transients.
    Null Hb uses independent innovations; degraded EEG loses modulation and timing.
    """
    if (min(n_subjects, n_trials) < 2 or not np.isfinite([fs_hz, duration_s, true_lag_s,
            coupling_sign, systemic_common_mode_amp]).all() or fs_hz <= 0
            or not 0 < true_lag_s < duration_s or coupling_sign not in (-1, 1) or systemic_common_mode_amp < 0):
        raise ValueError("invalid synthetic panel parameters")
    gen = _rng(seed)
    n, length = n_subjects * n_trials, round(duration_s * fs_hz)
    h, _ = canonical_double_gamma_hrf(fs_hz)
    # Dilation preserves the HRF shape and sets the response mode, not an extra onset delay.
    dilation = true_lag_s * fs_hz / h.argmax()
    kernel = np.interp(np.arange(max(2, round(len(h)*dilation))) / dilation, np.arange(len(h)), h)
    kernel /= kernel.sum()
    pad = len(kernel)
    sites = 6
    shared = gen.normal(size=(n, length + pad, 2))
    weights = np.array([[1, 0], [.9, .1], [.7, .4], [.2, .8], [0, 1], [-.5, .6]])
    def smooth(x: Array) -> Array:
        return gaussian_filter1d(x, max(0.5, fs_hz * .45), axis=1) * np.sqrt(fs_hz)

    source = smooth(shared @ weights.T + .55 * gen.normal(size=(n, length + pad, sites)))
    eeg = source[:, pad:]
    response = signal.fftconvolve(source, kernel[None, :, None], mode="full", axes=1)[:, pad:pad+length]
    opposite = coupling_sign * response + .15 * gen.normal(size=eeg.shape)
    phase = np.arange(length) * (2*np.pi*.1/fs_hz)
    systemic = np.broadcast_to(systemic_common_mode_amp * np.sin(phase)[None, :, None], eeg.shape)
    common = systemic + .08 * gen.normal(size=eeg.shape)
    null = smooth(gen.normal(size=source.shape))[:, pad:]

    def colors(opp: Array) -> Array:
        return np.stack(((common + opp)/np.sqrt(2), (common - opp)/np.sqrt(2)), axis=-1)

    # The imperfect decoder adds independent modulation noise and a 1 s temporal blur/delay.
    delay = min(pad, round(fs_hz))
    degraded = .25 * source[:, pad-delay:pad-delay+length] + smooth(gen.normal(size=eeg.shape))
    hb = colors(opposite)
    return dict(groups=np.repeat(np.arange(n_subjects), n_trials), coupled_eeg=eeg, coupled_hb=hb,
                uncoupled_null=(eeg, colors(null)), degraded_decoded=(degraded, hb.copy()),
                systemic=systemic, true_lag_s=true_lag_s)


def evaluate_eeg_informed_hrf_glm(eeg_trials: ArrayLike, hb_trials: ArrayLike,
                                  fs_hz: float, ar_lags: ArrayLike, groups: ArrayLike,
                                  rng: RNG = None, n_donor_perms: int = 20, *,
                                  conditions: ArrayLike | None = None) -> dict:
    """LOSO HRF + derivative GLM using the FIR evaluator's identical fold and donor rules.

    The causal trial-local convolution has zero pre-trial input. Drop its initial
    full kernel support so inferred gains cannot come from zero-padding.
    """
    eeg, hb = _panel(eeg_trials, hb_trials)
    h, d = canonical_double_gamma_hrf(fs_hz)
    if eeg.shape[1] <= len(h) + max(ar_lags) + 2:
        raise ValueError("insufficient trial support for the canonical HRF")
    design = np.concatenate([signal.fftconvolve(eeg, k[None, :, None], axes=1, mode="full")
                             [:, len(h)-1:eeg.shape[1]] for k in (h, d)], axis=-1)
    return evaluate_eeg_informed_fir_ridge(design, hb[:, len(h)-1:], fs_hz, [0], ar_lags,
                                          groups, rng, n_donor_perms, conditions=conditions, ridge=1e-8)


def compute_band_wpli(eeg_200hz: ArrayLike, fs_hz: float, band_hz: Sequence[float],
                      mask: ArrayLike | None = None) -> Array:
    """Frequency-domain wPLI on time × channels, 2 s Hann epochs, 50% overlap.

    Sum imaginary cross-spectra over supported epoch/frequency observations.
    Filtering never crosses a gap. Diagonal and undefined edges are NaN.
    """
    x = np.asarray(eeg_200hz, float)
    width = int(round(2*fs_hz))
    low, high = band_hz
    if x.ndim != 2 or not 0 < low < high <= fs_hz/2 or width < 4:
        raise ValueError("expected time × channels and a supported frequency band")
    if mask is not None:
        x = np.where(np.asarray(mask, bool), x, np.nan)
    out = np.full((x.shape[1], x.shape[1]), np.nan)
    if len(x) < width:
        return out
    epochs = np.lib.stride_tricks.sliding_window_view(x, width, axis=0)[::width//2]
    f = np.fft.rfftfreq(width, 1/fs_hz)
    spec = np.fft.rfft((epochs - epochs.mean(-1, keepdims=True)) * signal.windows.hann(width, sym=False))
    z = spec[..., (f >= low) & (f < high)].transpose(0, 2, 1).reshape(-1, x.shape[1])
    for j in range(1, x.shape[1]):
        ims = (z[:, :j] * z[:, j:j+1].conj()).imag
        den = np.nansum(abs(ims), axis=0)
        value = np.divide(abs(np.nansum(ims, axis=0)), den, out=np.full(j, np.nan), where=den > 0)
        out[j, :j] = out[:j, j] = value
    return out


def _continuous_pair(x: ArrayLike, y: ArrayLike, fs_hz: float, minimum: float) -> tuple[Array, Array]:
    a, b = np.asarray(x, float), np.asarray(y, float)
    if (a.ndim != 1 or a.shape != b.shape or not np.isfinite([a, b]).all()
            or fs_hz <= 0 or len(a)/fs_hz < minimum or min(a.std(), b.std()) == 0):
        raise ValueError(f"requires a finite nonconstant contiguous pair of at least {minimum} seconds")
    return a, b


def compute_pac_mi(hb: ArrayLike, eeg_amplitude: ArrayLike, fs_hz: float, *,
                   rng: RNG = None, n_perms: int = 99) -> dict:
    """Tort phase–amplitude modulation index, Hb 0.04–0.15 Hz phase and positive EEG amplitude."""
    h, a = _continuous_pair(hb, eeg_amplitude, fs_hz, 300)
    if a.min() < 0:
        raise ValueError("PAC requires nonnegative amplitude")
    filt = signal.sosfiltfilt(signal.butter(4, [.04, .15], fs=fs_hz, btype="bandpass", output="sos"), h)
    phase = np.angle(signal.hilbert(filt))
    edge = int(10*fs_hz)
    idx = np.floor((phase[edge:-edge] + np.pi) / (2*np.pi) * 18).astype(int).clip(0, 17)
    a = a[edge:-edge]
    counts = np.bincount(idx, minlength=18)
    def score(values):
        means = np.bincount(idx, weights=values, minlength=18) / np.maximum(counts, 1)
        p = means / means.sum()
        return float(1 - stats.entropy(p)/np.log(18)) if counts.min() else np.nan
    mi = score(a)
    null = [score(np.roll(a, k)) for k in _rng(rng).integers(edge, len(a)-edge, size=n_perms)]
    return dict(mi=mi, permutation_p=_pvalue(mi, null))


def compute_binned_transfer_entropy(eeg: ArrayLike, hb: ArrayLike, fs_hz: float, *,
                                    rng: RNG = None, n_perms: int = 99) -> dict:
    """Plug-in I(Hb[t]; EEG[t-1s] | Hb[t-1s]), four marginal quantile bins and shift null."""
    x, y = _continuous_pair(eeg, hb, fs_hz, 300)
    def bins(v):
        return np.searchsorted(np.quantile(v, [.25, .5, .75]), v).astype(int)
    x, y = bins(x), bins(y)
    step = max(1, round(fs_hz))
    def entropy(v):
        return stats.entropy(np.bincount(v), base=2)
    a, b = y[step:], y[:-step]
    base = entropy(a*4+b)-entropy(b)
    def score(v):
        c = v[:-step]
        return float(base + entropy(b*4+c) - entropy((a*4+b)*4+c))
    te = score(x)
    null = [score(np.roll(x, k)) for k in _rng(rng).integers(step, len(x)-step, size=n_perms)]
    return dict(te_bits=te, permutation_p=_pvalue(te, null))


def wavelet_phase_coherence(eeg: ArrayLike, hb: ArrayLike, fs_hz: float) -> float:
    """Diagnostic 0.1 Hz complex Morlet phase locking outside three-sigma edge support."""
    x, y = _continuous_pair(eeg, hb, fs_hz, 1200)
    sigma = 6 / (2*np.pi*.1)
    margin = int(np.ceil(3*sigma*fs_hz))
    t = np.arange(-margin, margin+1)/fs_hz
    wave = np.exp(2j*np.pi*.1*t - .5*(t/sigma)**2)
    phases = [np.angle(signal.fftconvolve(v-v.mean(), wave, mode="same")[margin:-margin]) for v in (x, y)]
    return float(abs(np.exp(1j*(phases[0]-phases[1])).mean()))
