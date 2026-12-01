from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from fit_open_dispersion_tail import fit_t, student_nll, interval_metrics


def test_student_density_and_trainable_scale_match_planted_tail():
    rng = np.random.default_rng(1200)
    n = 1800
    z = rng.normal(size=(n,1))
    e = (.65 * np.exp(.4*z) * rng.standard_t(3, size=(n,3)))
    subjects = np.repeat(np.arange(18), 100)
    model, _ = fit_t(z[:1200], e[:1200], subjects[:1200], .001, 3)
    var = model.predict(z[1200:])
    np.testing.assert_allclose(student_nll(e[1200:],var,3), -t.logpdf(e[1200:],3,scale=np.sqrt(var)),rtol=1e-10)
    assert .55 < model.coefficients[0] < 1.05
    const, _ = fit_t(z[:1200,:0],e[:1200],subjects[:1200],0,3)
    assert student_nll(e[1200:],var,3).mean() < student_nll(e[1200:],const.predict(z[1200:,:0]),3).mean()
    result = interval_metrics(e[1200:],{.9:t.ppf(.95,3)*np.sqrt(var)})
    assert .86 < result["coverage90"].mean() < .94
    np.testing.assert_allclose(result["below90"] + result["coverage90"] + result["above90"],1.)
