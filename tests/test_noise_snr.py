"""Noise variance and SNR: get_snr recovers the injected noise variance
and SNR, follows its formula, and handles no signals and pure noise.

SNR = (m/N + h^T h / (N <sigma^2>))^(1/2), with <sigma^2> = RSS /
(N - m - 2).
White noise, no filter or transients (N = n), 14 days at 100 s.
"""

import numpy as np
import pytest

import bats_prod as bats  # rename to the package name

T = np.arange(0, 14 * 86400, 100.0)
N = T.size
F, Q, A, PHI = 7.96e-4, 5000.0, 1.0, 2.5
SIGNAL = bats.get_model(T, F, Q, A, PHI)
RMS = np.sqrt(np.mean(SIGNAL**2))
NOISE = np.random.default_rng(1).standard_normal(T.size)


@pytest.mark.parametrize("snr", [1, 10, 100])
def test_noise_variance_and_snr_match_injected(snr):
    sigma = RMS / snr
    noise_variance, estimated_snr = bats.get_snr(T, SIGNAL + sigma * NOISE, [F, Q])
    assert abs(noise_variance / sigma**2 - 1) < 0.05
    assert abs(estimated_snr / snr - 1) < 0.05


def test_formula():
    d = SIGNAL + 0.3 * NOISE
    noise_variance, snr = bats.get_snr(T, d, [F, Q])
    rss = np.sum(bats.get_residual(T, d, [F, Q]) ** 2)
    assert noise_variance == pytest.approx(rss / (N - 2 - 2), rel=1e-12)
    expected = np.sqrt(2 / N + (d @ d - rss) / (N * noise_variance))
    assert snr == pytest.approx(expected, rel=1e-12)


def test_no_signals():
    d = SIGNAL + 0.3 * NOISE
    noise_variance, snr = bats.get_snr(T, d)
    assert noise_variance == pytest.approx(d @ d / (N - 2), rel=1e-12)
    assert snr == 0.0


def test_pure_noise_sits_near_the_floor():
    floor = np.sqrt(2 / N)  # each fitted function collects sigma^2
    noise_variance, snr = bats.get_snr(T, NOISE, [F, Q])
    assert abs(noise_variance - 1) < 0.05
    assert floor <= snr < 3 * floor


def test_defaults_match_explicit_arguments():
    d = SIGNAL + 0.3 * NOISE
    default = bats.get_snr(T, d, [F, Q])
    explicit = bats.get_snr(
        T, d, [[F, Q]], N=N, transients=bats.get_empty_transients(N)
    )
    np.testing.assert_allclose(default, explicit, rtol=1e-12)
