"""Signal parameters: get_model, get_amplitude_phase and the grid search
(get_probability_surface) recover f, Q, A and phi of one signal.

White noise, no filter or transients (N = n), 14 days at 100 s.
"""

import numpy as np

import bats_prod as bats  # rename to the package name

T = np.arange(0, 14 * 86400, 100.0)
F, Q = 7.96e-4, 5000.0  # Hz
A = 1.0
PHI = 2.5  # rad; away from +-pi, where the wrap is ambiguous
RESOLUTION = 1 / (T[-1] - T[0])  # Rayleigh frequency resolution (Hz)


def get_phase_error(phi, phi_true):
    return np.angle(np.exp(1j * (phi - phi_true)))


def get_noisy_data(sigma, seed=0):
    noise = np.random.default_rng(seed).standard_normal(T.size)
    return bats.get_model(T, F, Q, A, PHI) + sigma * noise


def test_model_is_a_damped_sinusoid():
    expected = A * np.exp(-np.pi * F * T / Q) * np.sin(2 * np.pi * F * T + PHI)
    np.testing.assert_allclose(
        bats.get_model(T, F, Q, A, PHI), expected, rtol=0, atol=1e-12
    )


def test_amplitude_phase_noiseless_round_trip():
    d = bats.get_model(T, F, Q, A, PHI)
    (A_hat,), (phi_hat,) = bats.get_amplitude_phase(T, d, [F, Q])
    np.testing.assert_allclose(A_hat, A, rtol=1e-9)
    np.testing.assert_allclose(get_phase_error(phi_hat, PHI), 0, atol=1e-9)


def test_amplitude_phase_with_noise():
    d = get_noisy_data(sigma=0.01)
    (A_hat,), (phi_hat,) = bats.get_amplitude_phase(T, d, [F, Q])
    np.testing.assert_allclose(A_hat, A, rtol=1e-2)
    np.testing.assert_allclose(get_phase_error(phi_hat, PHI), 0, atol=1e-2)


def test_surface_equals_log_prob():
    d = get_noisy_data(sigma=0.5)
    f_space, Q_space, log_prob = bats.get_probability_surface(
        T, d, F - 2e-8, F + 2e-8, 4000.0, 6250.0, 11, 7
    )
    for i, j in [(0, 0), (5, 3), (10, 6), (2, 5)]:
        expected = float(bats.get_log_prob(T, d, [f_space[i], Q_space[j]]))
        np.testing.assert_allclose(log_prob[i, j], expected, rtol=1e-9)


def test_grid_maximum_recovers_signal():
    d = get_noisy_data(sigma=0.5)
    f_space, Q_space, log_prob = bats.get_probability_surface(
        T, d, F - 5e-8, F + 5e-8, 3000.0, 8000.0, 201, 101
    )
    i, j = np.unravel_index(np.argmax(log_prob), log_prob.shape)
    assert abs(f_space[i] - F) < 0.5 * RESOLUTION
    assert abs(np.log(Q_space[j] / Q)) < np.log(1.1)
