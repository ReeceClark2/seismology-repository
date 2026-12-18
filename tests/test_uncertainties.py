"""Uncertainties: the reported f, Q, A and phi uncertainties of one mode
are calibrated over many noise realizations, and the Fisher
uncertainties agree with NUTS.

Runs the subband pipeline (filter, decimation, transients, search,
uncertainties, amplitudes) on one mode in white noise, 14 days at
0.1 Hz. Slow: a couple of minutes.
"""

import numpy as np

import bats_prod as bats  # rename to the package name

FS = 0.1  # Hz
T = np.arange(0, 14 * 86400, 1 / FS)
F, Q, A, PHI = 1.07e-3, 4000.0, 0.3, 0.3
DOMAIN = bats.get_domain(1.0e-3, 1.15e-3, 100.0, 1e4, FS)
REALIZATIONS = 50


def get_result(seed, **settings):
    rng = np.random.default_rng(seed)
    d = bats.get_model(T, F, Q, A, PHI) + rng.standard_normal(T.size)
    hyper = bats.subband_hyper(
        signal_step=1, seed=np.random.SeedSequence(seed), **settings
    )
    return bats.process_subband(bats.get_subband_task(T, d, FS, DOMAIN, hyper))


def get_z_scores(result):
    """z-scores of f, Q, A and phi of the one selected signal."""
    phase_error = np.angle(np.exp(1j * (result.phi[0] - PHI)))
    return [
        (result.f[0] - F) / result.f_std[0],
        (result.Q[0] - Q) / result.Q_std[0],
        (result.A[0] - A) / result.A_std[0],
        phase_error / result.phi_std[0],
    ]


def test_uncertainties_are_calibrated():
    z, misses = [], 0
    for seed in range(REALIZATIONS):
        result = get_result(seed)
        if len(result.f) != 1:
            misses += 1
            continue
        z.append(get_z_scores(result))
    z = np.array(z)
    assert misses <= 3
    for name, column in zip(("f", "Q", "A", "phi"), z.T):
        assert abs(column.mean()) < 0.4, name
        assert 0.7 < column.std() < 1.4, name


def test_fisher_agrees_with_nuts():
    fisher = get_result(0)
    nuts = get_result(0, nuts_posterior=True)
    assert len(fisher.f) == len(nuts.f) == 1
    np.testing.assert_allclose(fisher.f, nuts.f, atol=0.5 * np.max(nuts.f_std))
    for name in ("f_std", "Q_std", "A_std", "phi_std"):
        ratio = getattr(fisher, name) / getattr(nuts, name)
        assert np.all(np.abs(ratio - 1) < 0.25), (name, ratio)
