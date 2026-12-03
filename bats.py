# Standard library
import argparse
import csv
import multiprocessing as mp
import os
import random
import shutil
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import NamedTuple
from datetime import datetime
from pathlib import Path
import traceback
from time import perf_counter

# Configure Matplotlib before importing pyplot.
os.environ["MPLBACKEND"] = "Agg"

# Third-party
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import matplotlib
import numpy as np
import numpyro
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import cho_factor, cho_solve, solve_triangular
from matplotlib.patches import Ellipse
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_value
from scipy.optimize import brentq, least_squares, minimize
from scipy.signal import butter, sosfiltfilt, sosfreqz

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)


# Dataclasses ----------------------------------------------------------------------------

@dataclass
class GridSearchTask:
    f_min: float
    f_max: float
    Q_min: float
    Q_max: float
    f_points: int
    Q_points: int

# Linear algebra helpers -----------------------------------------------------------------

# Relative ridge added to the unit-diagonal (equilibrated) Gram matrix before Cholesky.
# Because the residual is recomputed explicitly, this biases the RSS only at second order.
GRAM_JITTER = 1e-12

# Trimming: only the front of the record is dropped, by trim_seconds (config), for physical reasons
# (the rupture, clipped or nonlinear early samples, large early aftershocks): before then the record is
# not a sum of freely decaying modes. The filter needs no trim: its start-up and end transients are part
# of the model (get_filter_transients), so the whole filtered record after the trim is fitted.
DEFAULT_TRIM_SECONDS = 0.0

# Downsampling: after filtering, each colony keeps every k-th sample. The filter is the anti-alias
# filter: content above the new Nyquist f_N folds to 2 f_N - f, so the fit band [.., fit_max] only
# receives content from f >= 2 f_N - fit_max. f_N is set so that frequency is where the zero-phase
# gain |H|^2 has fallen to ALIAS_GAIN (amplitude, -100 dB): the wings up to fit_max are kept intact
# and anything folded onto them is far below the fit-edge leakage.
ALIAS_GAIN = 1e-5

# A NUTS starting point exactly on a box edge maps to +-infinity in the unconstrained coordinates and
# gives no finite draws, so starting points and refined signals are kept this far (as a fraction of
# the box width) inside their box. For an 80 uHz frequency margin that is 0.16 nHz.
BOX_INTERIOR = 1e-6

# Bretthorst global likelihood: bound ratios R (upper / lower) of the Jeffreys priors on the
# amplitude scale delta and the noise sigma. They enter only as log(log R); delta matters only
# when comparing s = 0 with s >= 1.
BRETTHORST_RATIO_DELTA = 5e1

BRETTHORST_RATIO_SIGMA = 1e2

# Model selection (greedy stopping, bisection, pruning): "bretthorst" = Bretthorst's global likelihood
# log P(D | s signals) (get_bretthorst_glob_ll), "bic" = the BIC. Both are computed and logged either way.
DEFAULT_SELECTION = "bretthorst"
SCORE_NAMES = {"bretthorst": "Bretthorst", "bic": "BIC"}

# Subband filtering: Butterworth order, and the fraction of a signal's amplitude the zero-phase
# filter must keep at the core-band edges (the filter band is widened until it does).
DEFAULT_FILTER_ORDER = 8
DEFAULT_CORE_GAIN = 0.99

# Largest allowed 2-norm condition number of the normalized basis, sqrt(lambda_max / lambda_min) of the
# unit-diagonal Gram matrix. Above it the newest signal is (numerically) a combination of the others:
# 1,000 is an eigenvalue ratio of 1e6, an overlap of about 1 - 1e-6 for two signals, far beyond any
# pair the record can resolve. Such a model is invalid and ends the greedy search.
DEFAULT_MAX_CONDITION = 1e3

# Fit band: each side extends from the filter edge until the zero-phase amplitude gain |H|^2 falls
# to this value (1e-3 = -60 dB), so a mode beyond the fit band leaks in at no more than that
# fraction of its amplitude. Set per side: the upper skirt falls more slowly in linear frequency.
DEFAULT_FIT_EDGE_GAIN = 1e-3

# Filter transients: the transient basis keeps the directions of the raw pole exponentials whose singular
# value is above this fraction of the largest (the rest are numerically inside the kept span).
TRANSIENT_RANK_TOLERANCE = 1e-10
NOVELTY_JITTER = 1e-10
# Grid search evaluation. "blocked": the same Bretthorst log-probability on the same (f, Q) grid, with the
# damped sums factored exactly into a matrix product (see grid_search_blocked), in one process.
# "direct": one basis evaluation per grid point across a pool of worker processes (the original path).
GRID_METHOD = "blocked"
# Refinement at each checkpoint: "nuts+map" (NUTS, then MAP refinement from the best draw), "map" (MAP
# refinement straight from the greedy positions, no sampling) or "nuts" (best NUTS draw, no MAP).
REFINE_MODE = os.environ.get("BATS_REFINE_MODE", "nuts+map")   # --refine-mode sets BATS_REFINE_MODE, which spawned workers inherit
if REFINE_MODE not in ("nuts+map", "map", "nuts"):
    raise ValueError(f"REFINE_MODE must be 'nuts+map', 'map' or 'nuts', not {REFINE_MODE!r}")

def get_basis(t, fs, Qs):
    """Complex basis E_j(t) = exp(z_j t), z_j = -pi f_j / Q_j + 2 pi i f_j.

    The real model basis is G = [Re(E); Im(E)], i.e. rows [cos * decay; sin * decay].
    """
    z = -jnp.pi * fs / Qs + 2j * jnp.pi * fs
    E = jnp.exp(z[:, None] * t[None, :])
    return z, E

def get_cross_gram(t, z1, z2):
    """Analytic inner products between the real bases of z1 and z2 (uniform sampling).

    Returns the (2 s1, 2 s2) block [[cc, cs], [sc, ss]] with rows (cos_1, sin_1) and
    columns (cos_2, sin_2), computed from geometric sums in O(s1 s2).
    """
    n = t.shape[0]
    dt = t[1] - t[0]

    def geometric_sum(u):
        q = u * dt
        q = jnp.real(q) + 1j * (jnp.imag(q) - 2 * jnp.pi * jnp.round(jnp.imag(q) / (2 * jnp.pi)))
        denominator = jnp.where(q == 0, 1, jnp.expm1(q))
        series = jnp.where(q == 0, n, jnp.expm1(n * q) / denominator)
        return jnp.exp(u * t[0]) * series

    A = geometric_sum(z1[:, None] + z2[None, :])
    C = geometric_sum(z1[:, None] + jnp.conj(z2[None, :]))

    cc = 0.5 * jnp.real(A + C)
    cs = 0.5 * jnp.imag(A - C)
    sc = 0.5 * jnp.imag(A + C)
    ss = 0.5 * jnp.real(C - A)
    return jnp.block([[cc, cs], [sc, ss]])

def get_gram(t, z):
    g = get_cross_gram(t, z, z)
    return 0.5 * (g + g.T)

def get_basis_condition(t, signals):
    """2-norm condition number of the column-normalized basis [cos * decay, sin * decay]:
    sqrt(lambda_max / lambda_min) of the unit-diagonal Gram matrix (Gram eigenvalues are squared
    singular values). 1 for an orthogonal basis; it grows as signals become linearly dependent.
    Uses the analytic Gram matrix, so it costs O(s^2) plus a (2s x 2s) eigendecomposition.
    """
    fs, Qs = unpack_signals(signals, sort=False)
    if fs.shape[0] == 0:
        return 1.0
    z = -jnp.pi * fs / Qs + 2j * jnp.pi * fs
    g = get_gram(t, z)
    norms = jnp.sqrt(jnp.maximum(jnp.diag(g), jnp.finfo(g.dtype).tiny))
    g_normalized = g / jnp.outer(norms, norms)
    eigenvalues = jnp.linalg.eigvalsh(0.5 * (g_normalized + g_normalized.T))
    max_eigenvalue = jnp.maximum(jnp.max(eigenvalues), jnp.finfo(eigenvalues.dtype).tiny)
    min_eigenvalue = jnp.maximum(jnp.min(eigenvalues), jnp.finfo(eigenvalues.dtype).eps * max_eigenvalue)
    return float(jnp.sqrt(max_eigenvalue / min_eigenvalue))

def get_equilibrated_cholesky(g, jitter=GRAM_JITTER):
    """Lower Cholesky factor of D^-1 g D^-1 + jitter I, with D = sqrt(diag(g))."""
    D = jnp.sqrt(jnp.maximum(jnp.diag(g), jnp.finfo(g.dtype).tiny))
    g_scaled = g / jnp.outer(D, D) + jitter * jnp.eye(g.shape[0], dtype=g.dtype)
    return jnp.linalg.cholesky(g_scaled), D

def solve_amplitudes(g, b):
    """Solve g beta = b with Jacobi equilibration and a small relative ridge."""
    D = jnp.sqrt(jnp.maximum(jnp.diag(g), jnp.finfo(g.dtype).tiny))
    g_scaled = g / jnp.outer(D, D) + GRAM_JITTER * jnp.eye(g.shape[0], dtype=g.dtype)
    return cho_solve(cho_factor(g_scaled), b / D) / D

class FilterTransients(NamedTuple):
    """The zero-phase filter's start-up and end transients on one record's sample grid.

    z, tau: (K_raw / 2,) complex rates and anchors of the raw transient functions exp(z (t - tau)),
        whose real and imaginary parts are the K_raw real functions Psi (rows [Re...; Im...]).
    basis: (n, K) orthonormal real basis Phi of their span (K <= K_raw, numerically independent).
    raw_to_basis: (K_raw, K) map with Phi = Psi^T raw_to_basis, so inner products with Phi follow from
        the closed-form inner products with Psi.
    """
    z: jax.Array
    tau: jax.Array
    basis: jax.Array
    raw_to_basis: jax.Array

def get_filter_transients(t, filter_min, filter_max, filter_rate, order=DEFAULT_FILTER_ORDER):
    """Transient basis of the zero-phase Butterworth bandpass (filter_data) on the sample times t.

    The filter is linear and time-invariant, and a damped exponential is its eigenfunction. On the fitted
    window [t_0, t_end] the filtered record is therefore exactly
      - each mode times a complex gain (absorbed by its free amplitude and phase), plus
      - the forward pass's free response from its state at t_0: a combination of p_k^(n - n_0) for the
        filter's poles p_k; that state carries everything before the window (the trimmed samples, the
        modes' switch-on, the rupture), plus
      - the backward pass's free response from its state at t_end (including sosfiltfilt's end padding):
        a combination of p_k^(n_end - n), plus
      - filtered noise.
    With s_k = ln(p_k) filter_rate these are exp(s_k (t - t_0)) and exp(-s_k (t - t_end)). The poles come
    in conjugate pairs, so the real span is Re and Im of one of each pair: 2 x (number of poles) real
    functions (32 for order 8), for any decimation of t. Fitted with free amplitudes, they make the
    model of the filtered data exact, with no trim needed for the filter. Each raw function has
    magnitude 1 at its anchor and decays away from it; Phi is their orthonormalized span (SVD).
    """
    t = np.asarray(t, dtype=float)
    _, poles, _ = butter(order, [filter_min, filter_max], btype="bandpass", fs=filter_rate, output="zpk")
    rates = np.log(np.asarray(poles, dtype=complex)) * filter_rate
    upper = rates[rates.imag > 0]
    if 2 * len(upper) != len(rates):
        raise ValueError(f"Filter {1000 * filter_min:.3f}-{1000 * filter_max:.3f} mHz has real poles; the transient basis expects conjugate pairs.")
    z = np.concatenate((upper, -upper))
    tau = np.concatenate((np.full(len(upper), t[0]), np.full(len(upper), t[-1])))
    raw = np.exp(z[:, None] * (t[None, :] - tau[:, None]))
    psi = np.concatenate((raw.real, raw.imag))                       # (K_raw, n)
    u, singular_values, vt = np.linalg.svd(psi.T, full_matrices=False)
    keep = singular_values > TRANSIENT_RANK_TOLERANCE * singular_values[0]
    basis = u[:, keep]                                               # Phi = Psi^T V S^-1
    raw_to_basis = vt[keep].T / singular_values[keep][None, :]
    return FilterTransients(z=jnp.asarray(z), tau=jnp.asarray(tau), basis=jnp.asarray(basis), raw_to_basis=jnp.asarray(raw_to_basis))

def get_transient_count(transients):
    """Number of transient basis functions K (0 without transients)."""
    return 0 if transients is None else int(transients.basis.shape[1])

def get_effective_samples(t, B, transients=None):
    """Effective number of independent samples of the band-limited record, N = 2BT, less the K
    transient directions fitted with free amplitudes (the signals are fitted in what remains). B is the
    filter's statistical bandwidth B_eff (get_statistical_bandwidth) in the pipeline."""
    return int(2 * t[-1] * B) - get_transient_count(transients)

def remove_transients(d, transients):
    """d with its projection onto the transient span removed (d unchanged without transients)."""
    if transients is None:
        return d
    return d - transients.basis @ (transients.basis.T @ d)

def get_anchored_cross_gram(t, z1, tau1, z2, tau2, xp=jnp):
    """Closed-form inner products between the real bases of exp(z1 (t - tau1)) and exp(z2 (t - tau2)).

    Same block layout as get_cross_gram ([[cc, cs], [sc, ss]]: rows Re/Im of the first set, columns
    Re/Im of the second). Each geometric sum is taken from the end of the record where its terms are
    largest (the start when they decay, the end when they grow), so functions anchored at the end of a
    long record never overflow. xp: jnp (differentiable) or np.
    """
    n = t.shape[0]
    dt = t[1] - t[0]
    t_start = t[0]
    t_end = t[0] + (n - 1) * dt

    def sums(za, ta, zb, tb):
        u = za + zb
        growing = xp.real(u) > 0
        anchor = xp.where(growing, t_end, t_start)
        log_peak = za * (anchor - ta) + zb * (anchor - tb)          # log of the largest term, no cancellation
        q = xp.where(growing, -u, u) * dt
        q = xp.real(q) + 1j * (xp.imag(q) - 2 * xp.pi * xp.round(xp.imag(q) / (2 * xp.pi)))
        zero = q == 0
        series = xp.where(zero, n, xp.expm1(n * q) / xp.where(zero, 1, xp.expm1(q)))
        return xp.exp(log_peak) * series

    za, ta = z1[:, None], tau1[:, None]
    zb, tb = z2[None, :], tau2[None, :]
    A = sums(za, ta, zb, tb)
    C = sums(za, ta, xp.conj(zb), tb)
    cc = 0.5 * xp.real(A + C)
    cs = 0.5 * xp.imag(A - C)
    sc = 0.5 * xp.imag(A + C)
    ss = 0.5 * xp.real(C - A)
    return xp.concatenate((xp.concatenate((cc, cs), axis=1), xp.concatenate((sc, ss), axis=1)), axis=0)

def get_transient_overlap(t, z, transients, xp=jnp):
    """(2 s, K) inner products G Phi of the signal basis G = [Re E; Im E], E = exp(z t), with Phi."""
    raw = get_anchored_cross_gram(t, z, xp.zeros(z.shape[0]), xp.asarray(transients.z), xp.asarray(transients.tau), xp=xp)
    return raw @ xp.asarray(transients.raw_to_basis)

def get_projection_pieces(t, d, fs, Qs, transients=None):
    """Basis, amplitudes and explicit residual of the variable-projection fit.

    Returns (z, E, c, r): E_j(t) = exp(z_j t); c_j = beta_cos,j - i beta_sin,j, so the signals' part of
    the fit is Re(sum_j c_j E_j) = G^T beta with G = [Re(E); Im(E)]; r = d - model.
    With transients, the K transient functions Phi are fitted alongside with free amplitudes gamma:
    the signals are fitted to the data with the transient span removed (Gram G G^T - (G Phi)(G Phi)^T,
    right-hand side G d - (G Phi) Phi^T d), gamma = Phi^T (d - G^T beta), and r = d - G^T beta - Phi gamma.
    G Phi is closed-form (get_transient_overlap), so the only extra O(n) work is Phi^T d and Phi gamma.
    """
    z, E = get_basis(t, fs, Qs)
    Ed = E @ d                                            # (G d) as cos.d + i sin.d, one pass
    g = get_gram(t, z)
    h = jnp.concatenate((jnp.real(Ed), jnp.imag(Ed)))
    if transients is not None:
        overlap = get_transient_overlap(t, z, transients)          # G Phi, (2 s, K)
        d_transient = transients.basis.T @ d                       # Phi^T d
        g = g - overlap @ overlap.T
        g = 0.5 * (g + g.T)
        h = h - overlap @ d_transient
    beta = solve_amplitudes(g, h)
    k = fs.shape[0]
    c = beta[:k] - 1j * beta[k:]
    model = jnp.real(E.T @ c)                             # G^T beta, one pass
    if transients is not None:
        model = model + transients.basis @ (d_transient - overlap.T @ beta)
    r = d - model
    return z, E, c, r

@jax.custom_jvp
def get_stable_rss(t, d, fs, Qs, transients=None):
    """Residual sum of squares computed from an explicit residual vector.

    RSS = ||d - G^T beta (- Phi gamma)||^2 is stationary in the linear amplitudes, so conditioning errors
    in them only enter at second order, unlike sum(d^2) - b^T g^-1 b which loses ~kappa * eps * sum(d^2).
    Cost O(s n + s^3) (+ O(K n) with transients).

    Derivatives use the variable-projection identity (see get_stable_rss_jvp) instead of tracing
    autodiff through the exponentials, matrix products and Cholesky solve: about 2-4x faster
    value-plus-gradient, and second derivatives (Hessian-vector products) still work.
    """
    return jnp.sum(get_projection_pieces(t, d, fs, Qs, transients)[3] ** 2)

@get_stable_rss.defjvp
def get_stable_rss_jvp(primals, tangents):
    """Variable projection: the linear amplitudes minimize the RSS, so dRSS/dp = -2 sum_t r(t) dm/dp at
    fixed amplitudes (their dependence drops out at first order; the transient functions do not depend
    on f or Q). With m = Re(sum_j c_j E_j) and dE_j/dz_j = t E_j:

        dRSS/df_j = -2 Re[c_j (dz_j/df) (E (t r))_j],   dRSS/dQ_j = -2 Re[c_j (dz_j/dQ) (E (t r))_j],

    with dz/df = -pi / Q + 2 pi i and dz/dQ = pi f / Q^2: one extra matrix product. Exact up to the
    1e-12 ridge in the amplitude solve. Not differentiable in t, d or the transients (their tangents are ignored).
    """
    t, d, fs, Qs, transients = primals
    _, _, dfs, dQs, _ = tangents
    z, E, c, r = get_projection_pieces(t, d, fs, Qs, transients)
    w = c * (E @ (t * r))
    grad_fs = -2.0 * jnp.real(w * (-jnp.pi / Qs + 2j * jnp.pi))
    grad_Qs = -2.0 * jnp.real(w * (jnp.pi * fs / Qs ** 2))
    return jnp.sum(r ** 2), jnp.sum(grad_fs * dfs) + jnp.sum(grad_Qs * dQs)

def get_posterior_variance(t, d, B, signals, transients=None):
    """v = RSS / (N - m - 2), the noise scale of the Bretthorst covariance (N = 2BT - K).

    Proportional to the in-band noise level and independent of bandwidth, so values from
    different subbands and from the full band are comparable.
    """
    fs, Qs = unpack_signals(signals, sort=False)
    s = fs.shape[0]
    m = 2 * s
    N = get_effective_samples(t, B, transients)
    rss = jnp.sum(remove_transients(d, transients) ** 2) if s == 0 else get_stable_rss(t, d, fs, Qs, transients)
    return float(rss / max(N - m - 2.0, 1.0))

def get_subband_index(fs, band_edges):
    """Core subband that owns each frequency: [edge_k, edge_k+1), the last core closed above.

    Frequencies outside [edge_0, edge_-1] are assigned to the nearest end subband.
    """
    edges = np.asarray(band_edges)
    return np.clip(np.searchsorted(edges, np.asarray(fs), side="right") - 1, 0, len(edges) - 2)

def get_subband_scaled_covariance(signals, covariance, band_edges, subband_variances, full_variance):
    """Rescale a full-band Bretthorst covariance to each signal's subband noise level.

    Sigma_ij(local) = Sigma_ij(joint) * sqrt(v_k(i) v_k(j)) / v_full. Correlations are kept;
    variances follow the locally-white approximation. Each signal's subband k(i) is the core
    band that owns its frequency. Rows follow get_statistics' f-sorted, interleaved
    [f1, Q1, f2, Q2, ...] order.
    """
    signals = np.asarray(signals).reshape(-1, 2)
    subband_index = get_subband_index(np.sort(signals[:, 0]), band_edges)

    signal_scale = np.sqrt(np.asarray(subband_variances)[subband_index] / full_variance)
    parameter_scale = np.repeat(signal_scale, 2)
    scaled_covariance = np.asarray(covariance) * np.outer(parameter_scale, parameter_scale)

    return jnp.asarray(scaled_covariance), signal_scale, subband_index

def save_joint_uncertainties(path, fs, Qs, fs_unc_full, Qs_unc_full, signal_scale, subband_index):
    diagnostic_path = Path(path)
    diagnostic_path.mkdir(parents=True, exist_ok=True)

    with (diagnostic_path / "bretthorst_uncertainties.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Frequency", "Quality Factor", "Subband",
            "Frequency Uncertainty (subband sigma)", "Quality Factor Uncertainty (subband sigma)",
            "Frequency Uncertainty (full-band sigma)", "Quality Factor Uncertainty (full-band sigma)",
            "Noise Scale Ratio sqrt(v_subband / v_full)",
        ])
        writer.writerows(zip(
            np.asarray(fs), np.asarray(Qs), subband_index + 1,
            np.asarray(fs_unc_full) * signal_scale, np.asarray(Qs_unc_full) * signal_scale,
            np.asarray(fs_unc_full), np.asarray(Qs_unc_full),
            signal_scale,
        ))

def interleaved_indices(signal_indices):
    """Parameter indices [2i, 2i + 1, ...] of the given signals in an interleaved (f, log Q) layout."""
    signal_indices = np.asarray(signal_indices, dtype=int)
    return np.stack((2 * signal_indices, 2 * signal_indices + 1), axis=-1).ravel()

def prune_signals(t, d, B, signals, bounds, f_min, f_max, Q_min, Q_max, max_condition=DEFAULT_MAX_CONDITION, transients=None, selection=DEFAULT_SELECTION):
    """Backward elimination: drop the signal whose removal most improves the model-selection
    score (get_statistics' score: the global likelihood or the BIC, per selection), repeat.

    Remaining signals are not re-optimized after a removal, so each removal score is a
    lower bound on what a refit would give (the pruning is conservative).
    Cost per pass O(s * n s^2): one get_statistics (QR + Fisher) per candidate removal.
    """
    def score(candidate):
        return float(get_statistics(t, d, B, jnp.asarray(candidate), f_min, f_max, Q_min, Q_max, max_condition=max_condition, transients=transients, selection=selection)[-1])

    signals = np.array(signals, dtype=float).reshape(-1, 2)
    bounds = np.array(bounds, dtype=float).reshape(-1, 4)
    current = score(signals)
    removed = []

    while signals.shape[0] > 1:
        scores = np.array([score(np.delete(signals, j, axis=0)) for j in range(signals.shape[0])])
        j = int(np.argmax(scores))

        if not scores[j] > current:
            break

        removed.append(tuple(signals[j]))
        signals = np.delete(signals, j, axis=0)
        bounds = np.delete(bounds, j, axis=0)
        current = scores[j]

    return jnp.asarray(signals), jnp.asarray(bounds), removed

# Signal Update --------------------------------------------------------------------------

def get_log_prob(t, d, B, signals, transients=None):
    """Bretthorst's marginal posterior of (f, Q): (m - N)/2 log(RSS / sum d_perp^2), i.e. Bretthorst's
    [1 - m h^2 / (N d^2)]^((m - N) / 2), with the amplitudes and the noise level marginalized.

    With transients, the K filter-transient functions are fitted alongside with free amplitudes, also
    marginalized: d_perp is d with the transient span removed, N = 2BT - K its effective sample count,
    and the RSS is that of the full fit (get_stable_rss). The model of the filtered data is then exact.
    """
    # Permutation-invariant, so no sorting is needed inside the objective.
    fs, Qs = unpack_signals(signals, sort=False)
    m = 2 * fs.shape[0]
    N = get_effective_samples(t, B, transients)

    sum_sq_data = jnp.sum(remove_transients(d, transients) ** 2)
    rss = get_stable_rss(t, d, fs, Qs, transients)
    rss = jnp.maximum(rss, jnp.finfo(d.dtype).eps * sum_sq_data)

    return 0.5 * (m - N) * jnp.log(rss / sum_sq_data)

def get_novelty_function(t, existing):
    """Return f(signal) = 1 - ||P_existing e||^2 / ||e||^2 for a candidate's (cos, sin) pair.

    Uses analytic cross-Gram entries, so each candidate costs O(s^2) after one
    O(s^3) factorization. Returns None if there is nothing to compare against, or if the
    existing Gram matrix cannot be factorized (check disabled for that iteration).
    """
    existing = jnp.asarray(existing).reshape(-1, 2)

    if existing.shape[0] == 0:
        return None

    e_fs, e_Qs = existing[:, 0], existing[:, 1]
    z_e = -jnp.pi * e_fs / e_Qs + 2j * jnp.pi * e_fs
    L_e, D_e = get_equilibrated_cholesky(get_gram(t, z_e), NOVELTY_JITTER)

    if not bool(jnp.all(jnp.isfinite(L_e))):
        print("Warning: existing Gram matrix not factorizable; skipping novelty check.", flush=True)
        return None

    def novelty(signal):
        fs_c, Qs_c = unpack_signals(signal, sort=False)
        z_c = -jnp.pi * fs_c / Qs_c + 2j * jnp.pi * fs_c
        candidate_norm_sq = jnp.trace(get_gram(t, z_c))
        X = get_cross_gram(t, z_e, z_c) / D_e[:, None]
        Y = solve_triangular(L_e, X, lower=True)
        return 1.0 - jnp.sum(Y ** 2) / candidate_norm_sq

    return novelty

def grid_search(t, d, f_min, f_max, Q_min, Q_max, f_points, Q_points, batch_size=512, existing=None, min_novelty=0.0, B=None, transients=None):
    f_space = jnp.linspace(f_min, f_max, f_points)
    # B is the filter bandwidth (sets N = 2BT), not the searched frequency range.
    B = f_max - f_min if B is None else B

    Q_margin = 1e-6 * (Q_max - Q_min)
    Q_space = jnp.geomspace(Q_min + Q_margin, Q_max - Q_margin, Q_points)

    f_grid, Q_grid = jnp.meshgrid(f_space, Q_space, indexing="ij")
    signal_grid = jnp.stack([f_grid.ravel(), Q_grid.ravel()], axis=-1)

    evaluate_batch = jax.jit(
        jax.vmap(lambda signal: get_log_prob(t, d, B, signal, transients))
    )

    novelty_function = None
    if existing is not None and min_novelty > 0:
        novelty_function = get_novelty_function(t, existing)

    evaluate_novelty = jax.jit(jax.vmap(novelty_function)) if novelty_function is not None else None

    results = []
    novelties = []

    for start in range(0, signal_grid.shape[0], batch_size):
        batch = signal_grid[start:start + batch_size]
        results.append(evaluate_batch(batch))
        if evaluate_novelty is not None:
            novelties.append(evaluate_novelty(batch))

    log_probs = jnp.concatenate(results)

    # Candidates mostly inside the span of existing signals are not resolvable; mask them.
    if evaluate_novelty is not None:
        novelty = jnp.concatenate(novelties)
        log_probs = jnp.where(novelty >= min_novelty, log_probs, -jnp.inf)

    log_prob_space = log_probs.reshape(f_space.size, Q_space.size)

    probability_surface = (f_space, Q_space, log_prob_space)
    
    return probability_surface

def get_cross_gram_numpy(t, z1, z2):
    """NumPy version of get_cross_gram (same geometric sums and block layout), for the grid's novelty mask."""
    t = np.asarray(t, dtype=float)
    n = t.shape[0]
    dt = t[1] - t[0]

    def geometric_sum(u):
        q = u * dt
        q = q.real + 1j * (q.imag - 2 * np.pi * np.round(q.imag / (2 * np.pi)))
        zero = q == 0
        return np.exp(u * t[0]) * np.where(zero, n, np.expm1(n * q) / np.where(zero, 1, np.expm1(q)))

    A = geometric_sum(z1[:, None] + z2[None, :])
    C = geometric_sum(z1[:, None] + np.conj(z2)[None, :])
    return np.block([[0.5 * np.real(A + C), 0.5 * np.imag(A - C)], [0.5 * np.imag(A + C), 0.5 * np.real(C - A)]])

def get_single_gram_terms(t, z):
    """Diagonal 2x2 Gram entries (cc, cs, ss) of each single damped sinusoid exp(z t), vectorized over z.

    The same geometric sums as get_cross_gram (with z1 = z2), so the values match get_gram's.
    """
    t = np.asarray(t, dtype=float)
    n = t.shape[0]
    dt = t[1] - t[0]

    def geometric_sum(u):
        q = u * dt
        q = q.real + 1j * (q.imag - 2 * np.pi * np.round(q.imag / (2 * np.pi)))
        zero = q == 0
        series = np.where(zero, n, np.expm1(n * q) / np.where(zero, 1, np.expm1(q)))
        return np.exp(u * t[0]) * series

    A = geometric_sum(2 * z)
    C = geometric_sum(z + np.conj(z))
    return 0.5 * np.real(A + C), 0.5 * np.imag(A - C), 0.5 * np.real(C - A)

from scipy.linalg import solve_triangular as scipy_solve_triangular

def grid_search_blocked(t, d, f_min, f_max, Q_min, Q_max, f_points, Q_points, existing=None, min_novelty=0.0, B=None, transients=None):
    """Bretthorst's single-signal log-probability on the (f, Q) grid of grid_search, computed exactly.

    For one damped sinusoid the posterior depends on the data only through the damped sums
    b = sum_t d(t) exp(z t), z = 2 pi f (i - 1 / (2 Q)) (real part: cos * decay, imaginary: sin * decay),
    and the 2x2 Gram matrix g: RSS = sum d^2 - b^T g^-1 b and log p = (m - N)/2 log(RSS / sum d^2), as in
    get_log_prob. At fixed Q the grid frequencies are evenly spaced, so z_j = z_0 + j dz, and with
    j = a w + c, exp(z_j t) = exp(z_(a w) t) exp(c dz t) exactly. All F sums at that Q are then one
    (F / w x n) @ (n x w) matrix product, needing (F / w + w) n exponentials instead of F n. Nothing is
    approximated: same grid, model functions, Gram matrix and N; only the summation order differs.
    No FFT, no padding or windowing: the sums run over exactly the samples of t.
    With transients (as get_log_prob): the sums use d with the transient span removed, the 2x2 Gram
    matrix is that of the candidate with the transient span removed (closed-form overlaps G Phi), and
    N = 2BT - K.
    Returns (f_space, Q_space, log_prob_space) like grid_search, novelty-masked candidates at -inf.
    """
    t = np.asarray(t, dtype=float)
    d = np.asarray(remove_transients(jnp.asarray(d, dtype=float), transients), dtype=float)
    transients_np = None if transients is None else FilterTransients(*(np.asarray(field) for field in transients))
    f_space = np.linspace(f_min, f_max, f_points)
    B = f_max - f_min if B is None else B
    Q_margin = 1e-6 * (Q_max - Q_min)
    Q_space = np.geomspace(Q_min + Q_margin, Q_max - Q_margin, Q_points)

    m = 2
    N = get_effective_samples(t, B, transients)
    sum_sq_data = float(d @ d)
    floor = np.finfo(float).eps * sum_sq_data
    step = f_space[1] - f_space[0] if f_points > 1 else 0.0
    width = int(np.ceil(np.sqrt(f_points)))
    blocks = int(np.ceil(f_points / width))

    novelty_parts = None
    if existing is not None and min_novelty > 0 and np.asarray(existing).reshape(-1, 2).shape[0] > 0:
        existing = np.asarray(existing, dtype=float).reshape(-1, 2)
        z_e = -np.pi * existing[:, 0] / existing[:, 1] + 2j * np.pi * existing[:, 0]
        L_e, D_e = get_equilibrated_cholesky(get_gram(t, jnp.asarray(z_e)), NOVELTY_JITTER)
        L_e, D_e = np.asarray(L_e), np.asarray(D_e)
        if np.all(np.isfinite(L_e)):
            novelty_parts = (z_e, L_e, D_e)
        else:
            print("Warning: existing Gram matrix not factorizable; skipping novelty check.", flush=True)

    log_prob_space = np.empty((f_points, Q_points))
    for k, Q in enumerate(Q_space):
        rate = 2 * np.pi * (1j - 1 / (2 * Q))                  # z = rate * f
        giant = np.exp(np.outer(rate * (f_space[0] + np.arange(blocks) * width * step), t)) * d
        baby = np.exp(np.outer(rate * np.arange(width) * step, t))
        sums = (giant @ baby.T).ravel()[:f_points]           # b_cos + i b_sin for every grid frequency
        z = rate * f_space
        cc, cs, ss = get_single_gram_terms(t, z)
        if transients_np is not None:                        # remove the transient span from each candidate
            overlap = get_transient_overlap(t, z, transients_np, xp=np)   # (2 F, K): rows cos..., sin...
            overlap_c, overlap_s = overlap[:f_points], overlap[f_points:]
            cc = cc - np.sum(overlap_c ** 2, axis=1)
            cs = cs - np.sum(overlap_c * overlap_s, axis=1)
            ss = ss - np.sum(overlap_s ** 2, axis=1)
        bc, bs = sums.real, sums.imag
        determinant = cc * ss - cs ** 2
        projection = np.where(determinant > 0, (ss * bc ** 2 - 2 * cs * bc * bs + cc * bs ** 2) / np.where(determinant > 0, determinant, 1.0), 0.0)
        rss = np.maximum(sum_sq_data - projection, floor)
        log_prob = 0.5 * (m - N) * np.log(rss / sum_sq_data)

        if novelty_parts is not None:                        # as get_novelty_function, for all F candidates at once
            z_e, L_e, D_e = novelty_parts
            X = get_cross_gram_numpy(t, z_e, z) / D_e[:, None]   # (2 s, 2 F)
            Y = scipy_solve_triangular(L_e, X, lower=True, check_finite=False)
            novelty = 1.0 - (np.sum(Y[:, :f_points] ** 2, axis=0) + np.sum(Y[:, f_points:] ** 2, axis=0)) / (cc + ss)
            log_prob = np.where(novelty >= min_novelty, log_prob, -np.inf)

        log_prob_space[:, k] = log_prob

    return jnp.asarray(f_space), jnp.asarray(Q_space), jnp.asarray(log_prob_space)

def objective(t, d, B, f_min, f_max, Q_min, Q_max, transients=None):
    fs = numpyro.sample("fs", numpyro.distributions.Uniform(f_min, f_max).to_event(1))
    log_Qs = numpyro.sample("log_Qs", numpyro.distributions.Uniform(jnp.log(Q_min), jnp.log(Q_max)).to_event(1))

    Qs = numpyro.deterministic("Qs", jnp.exp(log_Qs))
    signals = jnp.stack((fs, Qs), axis=-1)

    numpyro.factor("surface", get_log_prob(t, d, B, signals, transients))
 
MAP_BOUND_TOLERANCE = 1e-3
MAX_TREE_DEPTH = 7

def map_refine_least_squares(t, d, B, signals, bounds, max_iterations=200, transients=None):
    """MAP refinement as bounded variable-projection least squares (scipy least_squares, method "trf").

    With m fixed, get_log_prob = (m - N)/2 log(RSS / sum d^2) is a decreasing function of the RSS, so
    the MAP in (f, log Q) within the boxes is the minimum of ||r||^2, r = d - P(f, Q) d the projected
    residual. The parameters are the box coordinates p = (x - lower) / width in [0, 1], x = (f, log Q),
    with the boxes as hard bounds: a signal at a box edge stops there and the others keep converging
    (no sigmoid, so no steps spent pushing towards an edge that can only be reached at infinity).
    Gauss-Newton trust-region steps (its model J^T J is positive semi-definite) with the exact Jacobian
    of r, one column per parameter (lax.map over JVPs, so memory stays at one n-vector per column).
    The residual is scaled by sqrt((N - m) / RSS_0), so the cost is in nats to first order. With
    transients, they are fitted alongside (get_projection_pieces) and N = 2BT - K.
    max_iterations caps the function evaluations (about one per iteration).
    """
    fs0, Qs0 = unpack_signals(signals, sort=False)
    bounds = jnp.asarray(bounds).reshape(-1, 4)
    s = fs0.shape[0]
    m = 2 * s
    N = get_effective_samples(t, B, transients)

    lower = jnp.concatenate((bounds[:, 0], jnp.log(bounds[:, 2])))
    upper = jnp.concatenate((bounds[:, 1], jnp.log(bounds[:, 3])))
    width = upper - lower
    x0 = jnp.concatenate((fs0, jnp.log(Qs0)))
    p0 = jnp.clip((x0 - lower) / width, MAP_BOUND_TOLERANCE, 1.0 - MAP_BOUND_TOLERANCE)

    def to_signals(p):
        x = lower + width * p
        return jnp.stack((x[:s], jnp.exp(x[s:])), axis=-1)

    def residual(p):
        fs, Qs = unpack_signals(to_signals(p), sort=False)
        return get_projection_pieces(t, d, fs, Qs, transients)[3]

    start_log_prob = float(get_log_prob(t, d, B, to_signals(p0), transients))
    rss0 = float(jnp.sum(residual(p0) ** 2))
    scale = np.sqrt(max(N - m, 1) / max(rss0, np.finfo(np.float64).tiny))

    residual_jit = jax.jit(residual)
    eye = jnp.eye(2 * s, dtype=p0.dtype)
    jacobian_jit = jax.jit(lambda p: jax.lax.map(lambda v: jax.jvp(residual, (p,), (v,))[1], eye).T)

    def fun(p):
        value = np.asarray(residual_jit(jnp.asarray(p)), dtype=np.float64) * scale
        return value if np.all(np.isfinite(value)) else np.full_like(value, 1e150)

    def jac(p):
        return np.asarray(jacobian_jit(jnp.asarray(p)), dtype=np.float64) * scale

    failure = {"accepted": False, "improvement": 0.0, "iterations": 0, "at_bound": 0, "free_gradient": float("nan"), "bound_gradient": float("nan")}
    try:
        result = least_squares(fun, np.asarray(p0, dtype=np.float64), jac=jac, bounds=(0.0, 1.0), method="trf",
                               x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-10, max_nfev=max_iterations)
    except Exception as error:
        print(f"MAP refinement failed ({error}); keeping the starting point.", flush=True)
        return jnp.stack((fs0, Qs0), axis=-1), {**failure, "message": str(error)}

    p_result = jnp.clip(jnp.asarray(result.x), BOX_INTERIOR, 1.0 - BOX_INTERIOR)   # trf may stop exactly on a bound
    final_log_prob = float(get_log_prob(t, d, B, to_signals(p_result), transients))
    accepted = bool(np.isfinite(final_log_prob) and final_log_prob >= start_log_prob)
    p_final = p_result if accepted else p0
    near_bound = (p_final < MAP_BOUND_TOLERANCE) | (p_final > 1.0 - MAP_BOUND_TOLERANCE)
    if accepted:
        near_bound = near_bound | jnp.asarray(result.active_mask != 0)
    signal_at_bound = near_bound[:s] | near_bound[s:]
    at_bound = int(jnp.sum(signal_at_bound))

    def log_prob_x(x):
        return get_log_prob(t, d, B, jnp.stack((x[:s], jnp.exp(x[s:])), axis=-1), transients)

    scaled_gradient = jnp.abs(jax.grad(log_prob_x)(lower + width * p_final) * width)
    signal_gradient = jnp.maximum(scaled_gradient[:s], scaled_gradient[s:])
    free_gradient = float(jnp.max(jnp.where(signal_at_bound, 0.0, signal_gradient))) if at_bound < s else float("nan")
    bound_gradient = float(jnp.max(jnp.where(signal_at_bound, signal_gradient, 0.0))) if at_bound > 0 else float("nan")

    info = {
        "accepted": accepted,
        "improvement": final_log_prob - start_log_prob if accepted else 0.0,
        "iterations": int(result.nfev),
        "message": str(result.message),
        "at_bound": at_bound,
        "free_gradient": free_gradient,
        "bound_gradient": bound_gradient,
    }
    return to_signals(p_final), info

def map_refine(t, d, B, signals, bounds, method="trf", max_iterations=200, gtol=1e-6, transients=None):
    """Refine a starting point to the posterior mode (MAP) within the NUTS prior box.

    method "trf" (default): bounded least squares, see map_refine_least_squares. The trust-region
    Newton methods below are kept for comparison.

    The NUTS prior is uniform in (f, log Q) on each signal's box, so the MAP in those
    coordinates is argmax get_log_prob. The box constraint is enforced by reparameterizing:
    the optimizer works on unconstrained u, with x = lower + width * sigmoid(u), so every
    step stays inside the box. The objective omits the change-of-variables Jacobian, so its
    optimum maps to the MAP in (f, log Q), not to the peak of the density in u.

    Second-order trust-region Newton with exact curvature:
      - "trust-krylov" (default): exact Hessian-vector products (forward-over-reverse),
        Lanczos/GLTR subproblem. Handles indefinite curvature away from the mode and needs
        memory of only a few gradients, independent of the number of parameters.
      - "trust-exact": dense exact Hessian assembled column by column from HVPs
        (sequential lax.map, so memory stays bounded). O(2s) HVPs per iteration; better
        for small s.

    The result is accepted only if it does not lower the log probability.
    """
    if method == "trf":
        return map_refine_least_squares(t, d, B, signals, bounds, max_iterations=max_iterations, transients=transients)

    fs0, Qs0 = unpack_signals(signals, sort=False)
    bounds = jnp.asarray(bounds).reshape(-1, 4)
    s = fs0.shape[0]

    lower = jnp.concatenate((bounds[:, 0], jnp.log(bounds[:, 2])))
    upper = jnp.concatenate((bounds[:, 1], jnp.log(bounds[:, 3])))
    width = upper - lower
    x0 = jnp.concatenate((fs0, jnp.log(Qs0)))
    p0 = jnp.clip((x0 - lower) / width, MAP_BOUND_TOLERANCE, 1.0 - MAP_BOUND_TOLERANCE)
    u0 = jnp.log(p0) - jnp.log1p(-p0)

    def to_signals(u):
        x = lower + width * jax.nn.sigmoid(u)
        return jnp.stack((x[:s], jnp.exp(x[s:])), axis=-1)

    def negative_log_prob(u):
        return -get_log_prob(t, d, B, to_signals(u), transients)

    gradient = jax.grad(negative_log_prob)
    value_and_grad = jax.jit(jax.value_and_grad(negative_log_prob))

    def hvp_raw(u, v):
        return jax.jvp(gradient, (u,), (v,))[1]

    hvp = jax.jit(hvp_raw)

    def fun(u):
        value, grad = value_and_grad(jnp.asarray(u))
        value = float(value)
        if not np.isfinite(value):
            # Non-finite trial points (e.g. Cholesky failure) are rejected by the trust region.
            return np.inf, np.zeros_like(u)
        return value, np.asarray(grad, dtype=np.float64)

    start_value = fun(np.asarray(u0, dtype=np.float64))[0]
    kwargs = {}

    if method == "trust-exact":
        eye = jnp.eye(2 * s, dtype=u0.dtype)
        dense_hessian = jax.jit(lambda u: jax.lax.map(lambda v: hvp_raw(u, v), eye))

        def hess(u):
            H = np.asarray(dense_hessian(jnp.asarray(u)), dtype=np.float64)
            return 0.5 * (H + H.T)

        kwargs["hess"] = hess
    else:
        kwargs["hessp"] = lambda u, v: np.asarray(hvp(jnp.asarray(u), jnp.asarray(v)), dtype=np.float64)

    try:
        result = minimize(fun, np.asarray(u0, dtype=np.float64), jac=True, method=method, options={"maxiter": max_iterations, "gtol": gtol}, **kwargs)
    except Exception as error:
        print(f"MAP refinement failed ({error}); keeping the starting point.", flush=True)
        return jnp.stack((fs0, Qs0), axis=-1), {"accepted": False, "improvement": 0.0, "iterations": 0, "message": str(error), "at_bound": 0, "free_gradient": float("nan"), "bound_gradient": float("nan")}

    accepted = bool(np.isfinite(result.fun) and result.fun <= start_value)
    u_final = jnp.asarray(result.x) if accepted else u0
    p_final = jax.nn.sigmoid(u_final)
    near_bound = (p_final < MAP_BOUND_TOLERANCE) | (p_final > 1.0 - MAP_BOUND_TOLERANCE)
    signal_at_bound = near_bound[:s] | near_bound[s:]
    at_bound = int(jnp.sum(signal_at_bound))

    # Convergence check (one extra gradient): d log p / d(x / box width) in (f, log Q),
    # so f and log Q are comparable, in nats per box width. Near zero = stationary.
    def log_prob_x(x):
        return get_log_prob(t, d, B, jnp.stack((x[:s], jnp.exp(x[s:])), axis=-1), transients)

    x_final = lower + width * p_final
    scaled_gradient = jnp.abs(jax.grad(log_prob_x)(x_final) * width)
    signal_gradient = jnp.maximum(scaled_gradient[:s], scaled_gradient[s:])
    free_gradient = float(jnp.max(jnp.where(signal_at_bound, 0.0, signal_gradient))) if at_bound < s else float("nan")
    bound_gradient = float(jnp.max(jnp.where(signal_at_bound, signal_gradient, 0.0))) if at_bound > 0 else float("nan")

    info = {
        "accepted": accepted,
        "improvement": float(start_value - result.fun) if accepted else 0.0,
        "iterations": int(result.nit),
        "message": str(result.message),
        "at_bound": at_bound,
        "free_gradient": free_gradient,
        "bound_gradient": bound_gradient,
    }

    return to_signals(u_final), info

def get_nuts_diagnostics(fs, log_Qs, extra_fields, max_tree_depth=MAX_TREE_DEPTH):
    """Sampler diagnostics on f-sorted draws, arrays shaped (chains, draws, s).

    Sorting each draw by f is a relabelling that removes most label switching, so per-index
    ESS and split R-hat are meaningful except where neighbouring signals genuinely swap.
    """
    fs = np.asarray(fs)
    log_Qs = np.asarray(log_Qs)
    Qs = np.exp(log_Qs)
    n_chains, n_draws, n_signals = fs.shape

    diverging = np.asarray(extra_fields["diverging"])
    num_steps = np.asarray(extra_fields["num_steps"])
    accept_prob = np.asarray(extra_fields["accept_prob"])

    def ess(x):
        return np.asarray(effective_sample_size(x)) if n_draws >= 2 else np.full(n_signals, np.nan)

    def rhat(x):
        return np.asarray(split_gelman_rubin(x)) if n_draws >= 4 else np.full(n_signals, np.nan)

    ddof = 1 if n_chains * n_draws > 1 else 0

    return {
        "chains": n_chains,
        "draws_per_chain": n_draws,
        "divergent": int(np.sum(diverging)),
        "divergent_fraction": float(np.mean(diverging)),
        "max_tree_depth_fraction": float(np.mean(num_steps >= 2 ** max_tree_depth - 1)),
        "mean_accept_prob": float(np.mean(accept_prob)),
        "f_mean": fs.mean(axis=(0, 1)),
        "f_sd": fs.std(axis=(0, 1), ddof=ddof),
        "Q_mean": Qs.mean(axis=(0, 1)),
        "Q_sd": Qs.std(axis=(0, 1), ddof=ddof),
        "ess_f": ess(fs),
        "ess_log_Q": ess(log_Qs),
        "rhat_f": rhat(fs),
        "rhat_log_Q": rhat(log_Qs),
    }

SAMPLE_BLOCK = 50

def nuts(t, d, B, signals, bounds, warmup, sample, chains, rng_key_value=None, refine=True, return_diagnostics=False, tag="", sample_seconds=None, transients=None):
    """NUTS from the given signals, then MAP refinement from the best draw.

    sample is the maximum number of post-warmup draws per chain. With sample_seconds > 0, draws are
    taken in blocks of SAMPLE_BLOCK and sampling stops after the first block that ends past
    sample_seconds; the clock starts after warmup, so warmup always completes. The chain continues
    across blocks from its last state, so the draws are the same as one uninterrupted run.
    """
    f_init, Q_init = unpack_signals(signals, sort=False)
    bounds = jnp.asarray(bounds).reshape(-1, 4)
    fs_min = bounds[:, 0].astype(f_init.dtype)
    fs_max = bounds[:, 1].astype(f_init.dtype)
    Qs_min = bounds[:, 2].astype(Q_init.dtype)
    Qs_max = bounds[:, 3].astype(Q_init.dtype)
    # Start strictly inside each box: a value on an edge is +-infinity in the unconstrained space.
    f_inset = BOX_INTERIOR * (fs_max - fs_min)
    f_init = jnp.clip(f_init, fs_min + f_inset, fs_max - f_inset)
    log_Q_inset = BOX_INTERIOR * (jnp.log(Qs_max) - jnp.log(Qs_min))
    Q_init = jnp.exp(jnp.clip(jnp.log(Q_init), jnp.log(Qs_min) + log_Q_inset, jnp.log(Qs_max) - log_Q_inset))
    init_strategy = init_to_value(values={"fs": f_init, "log_Qs": jnp.log(Q_init)})

    if REFINE_MODE == "map":                                   # no sampling: refine from the (box-clipped) greedy positions
        returned_signals, map_info = map_refine(t, d, B, jnp.stack((f_init, Q_init), axis=-1), bounds, transients=transients)
        prefix = f"{tag} " if tag else ""
        print(
            f"{prefix}MAP refinement without NUTS ({len(returned_signals)} signals): accepted={map_info['accepted']}, "
            f"+{map_info['improvement']:.3f} nats, {map_info['iterations']} iterations; {map_info['message']}\n",
            flush=True,
        )
        return (returned_signals, bounds, None) if return_diagnostics else (returned_signals, bounds)
    refine = refine and REFINE_MODE != "nuts"

    if rng_key_value is None:
        rng_key_value = random.randint(1, 10_000)

    warmup_key, _ = jax.random.split(jax.random.PRNGKey(int(rng_key_value)))
    kernel = NUTS(objective, init_strategy=init_strategy, max_tree_depth=MAX_TREE_DEPTH)
    time_limited = sample_seconds is not None and sample_seconds > 0
    block = min(SAMPLE_BLOCK, sample) if time_limited else sample
    model_kwargs = dict(t=t, d=d, B=B, f_min=fs_min, f_max=fs_max, Q_min=Qs_min, Q_max=Qs_max, transients=transients)
    extra_names = ("potential_energy", "diverging", "accept_prob", "num_steps")

    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=block, num_chains=chains, chain_method="parallel", progress_bar=False)
    warmup_start = perf_counter()
    mcmc.warmup(warmup_key, **model_kwargs)
    jax.block_until_ready(mcmc.post_warmup_state)
    warmup_elapsed = perf_counter() - warmup_start

    # Sample in blocks, each continuing from the previous block's last state. device_get waits for
    # the block to finish, so the clock measures completed sampling.
    sample_blocks, extra_blocks = [], []
    drawn = 0
    stopped_by_time = False
    sampling_start = perf_counter()
    while drawn < sample:
        mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=extra_names, **model_kwargs)
        sample_blocks.append(jax.device_get(mcmc.get_samples(group_by_chain=True)))
        extra_blocks.append(jax.device_get(mcmc.get_extra_fields(group_by_chain=True)))
        mcmc.post_warmup_state = mcmc.last_state
        drawn = min(drawn + block, sample)
        if time_limited and drawn < sample and perf_counter() - sampling_start > sample_seconds:
            stopped_by_time = True
            break
    sampling_elapsed = perf_counter() - sampling_start

    samples = {name: jnp.asarray(np.concatenate([b[name] for b in sample_blocks], axis=1)[:, :drawn]) for name in sample_blocks[0]}
    extra_fields = {name: jnp.asarray(np.concatenate([b[name] for b in extra_blocks], axis=1)[:, :drawn]) for name in extra_names}

    prefix = f"{tag} " if tag else ""
    limit_note = f", stopped at the {sample_seconds:.0f} s limit" if stopped_by_time else ""
    print(
        f"{prefix}NUTS ({f_init.shape[0]} signals, {chains} chain(s)): warmup {warmup} in {warmup_elapsed:.1f} s; "
        f"sampled {drawn} of {sample} draws per chain ({drawn * chains} total) in {sampling_elapsed:.1f} s{limit_note}\n",
        flush=True,
    )

    fs = samples["fs"]
    log_Qs = samples["log_Qs"]

    order = jnp.argsort(fs, axis=-1)
    fs = jnp.take_along_axis(fs, order, axis=-1)
    log_Qs = jnp.take_along_axis(log_Qs, order, axis=-1)
    draws = jnp.stack((fs, log_Qs), axis=-1).reshape(-1, f_init.shape[0], 2)
    orders = order.reshape(-1, f_init.shape[0])

    valid = jnp.isfinite(extra_fields["potential_energy"]) & ~extra_fields["diverging"]
    valid = valid.reshape(-1)

    if not bool(jnp.any(valid)):
        raise ValueError("NUTS produced no finite, non-divergent post-warmup draws.")

    draws = draws[valid]
    orders = orders[valid]

    # Start from the draw with the highest log probability (closest to the mode). The NUTS
    # potential energy includes the unconstraining Jacobian, so get_log_prob is evaluated
    # directly; lax.map keeps memory at one evaluation at a time.
    candidate_signals = jnp.stack((draws[..., 0], jnp.exp(draws[..., 1])), axis=-1)
    draw_log_probs = jax.lax.map(lambda candidate: get_log_prob(t, d, B, candidate, transients), candidate_signals)
    draw_log_probs = jnp.where(jnp.isfinite(draw_log_probs), draw_log_probs, -jnp.inf)
    selected_index = jnp.argmax(draw_log_probs)
    selected = draws[selected_index]
    selected_order = orders[selected_index]

    returned_signals = jnp.stack((selected[:, 0], jnp.exp(selected[:, 1])), axis=-1)
    returned_bounds = bounds[selected_order]

    if refine:
        returned_signals, map_info = map_refine(t, d, B, returned_signals, returned_bounds, transients=transients)
        prefix = f"{tag} " if tag else ""
        print(
            f"{prefix}MAP refinement ({len(returned_signals)} signals): accepted={map_info['accepted']}, "
            f"+{map_info['improvement']:.3f} nats, {map_info['iterations']} iterations; {map_info['message']}\n"
            f"{prefix}  max |grad| per box width: free {map_info['free_gradient']:.2e}, "
            f"at bound {map_info['bound_gradient']:.2e} ({map_info['at_bound']} signal(s) at a box bound)\n",
            flush=True,
        )

    if return_diagnostics:
        # fs and log_Qs are (chains, draws, s), each draw already sorted by f.
        diagnostics = get_nuts_diagnostics(fs, log_Qs, extra_fields)
        return returned_signals, returned_bounds, diagnostics

    return returned_signals, returned_bounds

# Orchestrators ---------------------------------------------------------------------------

def _run_grid_search(args):
    t, d, task, existing, min_novelty, B, transients = args

    return grid_search(
        t=t,
        d=d,
        f_min=task.f_min,
        f_max=task.f_max,
        Q_min=task.Q_min,
        Q_max=task.Q_max,
        f_points=task.f_points,
        Q_points=task.Q_points,
        existing=existing,
        min_novelty=min_novelty,
        B=B,
        transients=transients,
    )

def grid_search_orchestrator(path, signals, t, d, f_min, f_max, Q_min, Q_max, f_points, Q_points, cores, min_novelty=0.0, B=None, transients=None):
    f_margin = 1e-6 * (f_max - f_min)
    full_f_space = np.linspace(f_min + f_margin, f_max - f_margin, f_points)

    if GRID_METHOD == "blocked":
        existing = np.asarray(signals).reshape(-1, 2)
        B = f_max - f_min if B is None else B
        try:
            from threadpoolctl import threadpool_limits
            limits = threadpool_limits(limits=max(1, int(cores)))
        except ImportError:                                      # BLAS then uses its default thread count
            limits = None
        try:
            probability_surface = grid_search_blocked(t, d, float(full_f_space[0]), float(full_f_space[-1]), Q_min, Q_max, f_points, Q_points,
                                                      existing=existing, min_novelty=min_novelty, B=B, transients=transients)
        finally:
            if limits is not None:
                limits.unregister()
        return select_grid_maximum(path, signals, probability_surface)

    boundaries = np.linspace(
        0, f_points, cores + 1, dtype=int
    )

    tasks = []

    for i in range(cores):
        start = boundaries[i]
        stop = boundaries[i + 1]

        tasks.append(
            GridSearchTask(
                f_min=float(full_f_space[start]),
                f_max=float(full_f_space[stop - 1]),
                Q_min=Q_min,
                Q_max=Q_max,
                f_points=stop - start,
                Q_points=Q_points,  # Do not divide this
            )
        )

    existing = np.asarray(signals).reshape(-1, 2)
    B = f_max - f_min if B is None else B
    args = [(t, d, task, existing, min_novelty, B, transients) for task in tasks]

    ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(max_workers=cores, mp_context=ctx) as executor:
        surfaces = list(executor.map(_run_grid_search, args))

    log_prob_space = jnp.concatenate(
        [surface[2] for surface in surfaces],
        axis=0,
    )
    f_space = jnp.concatenate(
        [surface[0] for surface in surfaces],
        axis=0,
    )
    Q_space = surfaces[0][1]

    probability_surface = (
        f_space,
        Q_space,
        log_prob_space,
    )
    return select_grid_maximum(path, signals, probability_surface)

def select_grid_maximum(path, signals, probability_surface):
    """Plot the surface and return the (f, Q) of its maximum, or None if every candidate is masked."""
    f_space, Q_space, log_prob_space = probability_surface
    if not bool(jnp.any(jnp.isfinite(log_prob_space))):
        return None

    plot_probability_surface(f"Probability Surface {len(signals)}", path / "diagnostic" / "probability_surface" / f"probability_surface_{len(signals)}.png", probability_surface)

    f_space, Q_space, log_prob_space = probability_surface
    best_index = jnp.unravel_index(jnp.argmax(log_prob_space), log_prob_space.shape)

    f_index, Q_index = best_index
    signal = (f_space[f_index], Q_space[Q_index])

    return signal

def _nuts_worker(args):
    checkpoint, t, d, B, warmup, sample, cores_per_worker, seed, tag, sample_seconds, transients = args
    signals, bounds = checkpoint[0], checkpoint[1]

    return nuts(
        t=t,
        d=d,
        B=B,
        signals=signals,
        bounds=bounds,
        warmup=warmup,
        sample=sample,
        chains=cores_per_worker,
        rng_key_value=seed,
        tag=tag,
        sample_seconds=sample_seconds,
        transients=transients,
    )

def nuts_orchestrator(checkpoints, t, d, B, warmup, sample, devices, tag="", sample_seconds=None, transients=None):
    if not checkpoints:
        return []

    n_checkpoints = len(checkpoints)
    n_workers = min(devices, n_checkpoints)
    devices_per_worker = max(1, devices // n_checkpoints)

    tasks = [(checkpoint, t, d, B, warmup, sample, devices_per_worker, index, tag, sample_seconds, transients) for index, checkpoint in enumerate(checkpoints)]
    ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as executor:
        optimized_checkpoints = list(executor.map(_nuts_worker, tasks))

    return optimized_checkpoints

def _colony_worker(args):
    ind, t_raw, d_raw, band_edges, Q_min, Q_max, f_points, Q_points, f_margin, log_Q_margin, depth, warmup, sample, devices_per_colony, cores_per_colony, diagnostics, signal_step, path, min_novelty, prune, fit_edge_gain, trim_seconds, filter_order, core_gain, max_condition, sample_seconds, downsample, selection = args
    n_subbands = len(band_edges) - 1
    core_min = float(band_edges[ind])
    core_max = float(band_edges[ind + 1])
    colony_path = path / f"{round(1000 * core_min, 2)}r{round(1000 * core_max, 2)}mHz_{ind + 1}r{n_subbands}"

    # Three ranges: the core [core_min, core_max] decides which signals this colony keeps; the
    # filter band is widened so the filter keeps >= core_gain of the amplitude at the core edges;
    # the fit band extends each side until the filter's gain falls to fit_edge_gain, so modes leaking
    # in from beyond the filter edges are fitted where they are. Ranges may extend past the global band.
    sampling_rate = 1 / np.mean(np.diff(t_raw))
    filter_min, filter_max, core_edge_gain = get_filter_band(core_min, core_max, sampling_rate, filter_order, core_gain)
    fit_min, fit_max = get_fit_band(filter_min, filter_max, sampling_rate, filter_order, fit_edge_gain)
    core = (core_min, core_max, ind == n_subbands - 1)
    filter_band = (filter_min, filter_max, core_edge_gain)

    signals, bounds, posterior_variance, marginal = colony(t_raw, d_raw, fit_min, fit_max, Q_min, Q_max, f_points, Q_points, f_margin, log_Q_margin, depth, warmup, sample, devices_per_colony, cores_per_colony, diagnostics, signal_step, colony_path, min_novelty, prune, core, trim_seconds, filter_band, filter_order, max_condition, sample_seconds, downsample, selection)

    marginal["summary"]["subband"] = ind + 1
    return ind, np.asarray(signals), np.asarray(bounds), posterior_variance, marginal

def colony_orchestrator(path, t_raw, d_raw, band_edges, Q_min, Q_max, f_points, Q_points, f_margin, log_Q_margin, depth, warmup, sample, devices, cores, diagnostics, signal_step, min_novelty=0.0, prune=False, fit_edge_gain=DEFAULT_FIT_EDGE_GAIN, trim_seconds=DEFAULT_TRIM_SECONDS, filter_order=DEFAULT_FILTER_ORDER, core_gain=DEFAULT_CORE_GAIN, max_condition=DEFAULT_MAX_CONDITION, sample_seconds=None, downsample=True, selection=DEFAULT_SELECTION):
    n_subbands = len(band_edges) - 1
    n_workers = min(devices, n_subbands)
    devices_per_colony = devices // n_workers
    cores_per_colony = cores // n_workers

    tasks = [(ind, t_raw, d_raw, band_edges, Q_min, Q_max, f_points, Q_points, f_margin, log_Q_margin, depth, warmup, sample, devices_per_colony, cores_per_colony, diagnostics, signal_step, path, min_novelty, prune, fit_edge_gain, trim_seconds, filter_order, core_gain, max_condition, sample_seconds, downsample, selection) for ind in range(n_subbands)]
    ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as executor:
        results = list(executor.map(_colony_worker, tasks))

    results.sort(key=lambda result: result[0])
    signals = jnp.concatenate([jnp.asarray(result[1]).reshape(-1, 2) for result in results], axis=0)
    bounds = jnp.concatenate([jnp.asarray(result[2]).reshape(-1, 4) for result in results], axis=0)
    subband_variances = np.array([result[3] for result in results], dtype=float)
    marginals = [result[4] for result in results]

    return signals, bounds, subband_variances, marginals

# Evaluation (critical) -------------------------------------------------------------------

def get_mean_sq_proj(t, d, B, signals):
    fs, Qs = unpack_signals(signals)
    ks = jnp.pi * fs / Qs

    omegas = fs * 2.0 * jnp.pi
    
    n_signals = fs.shape[0]
    r = n_signals * 2
    m = n_signals * 2
    N = int(2 * t[-1] * B)

    arg = omegas[:, None] * t[None, :]
    decay = jnp.exp(-ks[:, None] * t[None, :])

    # Build the non-orthogonal model matrix G and its Gram matrix
    G = jnp.vstack((jnp.cos(arg) * decay, jnp.sin(arg) * decay))
    g = G @ G.T
    g = 0.5 * (g + g.T)

    eigenvalues, eigenvectors = jnp.linalg.eigh(g)
    threshold = jnp.finfo(g.dtype).eps ** 0.5 * jnp.max(eigenvalues)
    eigenvalues = jnp.where(eigenvalues > threshold, eigenvalues, threshold)
    H = (eigenvectors / jnp.sqrt(eigenvalues)).T @ G
    h = H @ d
    

    mean_sq_proj = (1 / m) * jnp.sum(h ** 2)

    return mean_sq_proj

def get_glob_ll(t, d, signals, f_min, f_max, Q_min, Q_max, B=None):
    fs, Qs = unpack_signals(signals)
    s = fs.shape[0]
    B = f_max - f_min if B is None else B   # filter bandwidth; [f_min, f_max] is the fit band
    N = int(2 * t[-1] * B)
    m = 2 * s

    if s == 0:
        residual_sq = (N / len(d)) * jnp.sum(d ** 2)
        full_rank = True
        in_bounds = True
    else:
        ks = jnp.pi * fs / Qs
        arg = (2.0 * jnp.pi * fs)[:, None] * t[None, :]
        decay = jnp.exp(-ks[:, None] * t[None, :])
        G = jnp.vstack((jnp.cos(arg) * decay, jnp.sin(arg) * decay)).T

        U, R = jnp.linalg.qr(G, mode="reduced")
        residual = d - U @ (U.T @ d)
        residual_sq = (N / len(d)) * jnp.sum(residual ** 2)

        diagonal = jnp.abs(jnp.diag(R))
        tolerance = jnp.finfo(G.dtype).eps * max(G.shape) * jnp.max(diagonal)
        full_rank = jnp.all(diagonal > tolerance)
        in_bounds = jnp.all((fs >= f_min) & (fs <= f_max) & (Qs >= Q_min) & (Qs <= Q_max))

    noise_variance = residual_sq / (N - m - 2.0)

    log_likelihood = -0.5 * (N * jnp.log(2.0 * jnp.pi * noise_variance) + residual_sq / noise_variance)
    score = log_likelihood - 2.0 * s * jnp.log(N)

    valid = (N > m + 2.0) & (residual_sq > 0) & (noise_variance > 0) & full_rank & in_bounds
    return jnp.where(valid, score, -jnp.inf)

def get_condition_number(t, d, B, signals):
    fs, Qs = unpack_signals(signals)
    ks = jnp.pi * fs / Qs

    omegas = fs * 2.0 * jnp.pi
    
    n_signals = fs.shape[0]
    r = n_signals * 2
    m = n_signals * 2
    N = int(2 * t[-1] * B)

    arg = omegas[:, None] * t[None, :]
    decay = jnp.exp(-ks[:, None] * t[None, :])

    # Build the non-orthogonal model matrix G and its Gram matrix
    G = jnp.vstack((jnp.cos(arg) * decay, jnp.sin(arg) * decay))
    g = G @ G.T
    g = 0.5 * (g + g.T)

    norms = jnp.sqrt(jnp.diag(g))
    g = g / jnp.outer(norms, norms)

    eigenvalues = jnp.linalg.eigvalsh(g)

    max_eigenvalue = jnp.max(eigenvalues)
    min_eigenvalue = jnp.maximum(jnp.min(eigenvalues), jnp.finfo(eigenvalues.dtype).eps * max_eigenvalue)

    # Gram eigenvalues are squared singular values.
    k2 = jnp.sqrt(max_eigenvalue / min_eigenvalue)
    return k2

def get_model(t, d, signals, transients=None):
    """Least-squares fit of the signals (and, with transients, the filter transients) to d, as a time
    series. Includes the transient part, since that is part of the filtered data being modelled."""
    fs, Qs = unpack_signals(signals)
    if fs.shape[0] == 0:
        return d - remove_transients(d, transients)
    return d - get_projection_pieces(t, d, fs, Qs, transients)[3]

def get_parameter_model(t, start_hours, reference_hours, fs, Qs, amplitudes, phases, gain=None):
    """Model sum_j A_j exp(-pi f_j t / Q_j) sin(2 pi f_j t + phi_j) from given amplitudes and phases.

    t = 0 is start_hours on the raw clock; amplitudes and phases are given at reference_hours (as in
    the marginal result), so they are first moved to t = 0. gain (complex, per signal) applies a filter
    to the model, so it can be compared with filtered data. Nothing is fitted. Returns the model and the
    amplitudes and phases at t = 0 (including the gain).
    """
    t = np.asarray(t, dtype=float)
    fs = np.asarray(fs, dtype=float)
    Qs = np.asarray(Qs, dtype=float)
    delta = (start_hours - reference_hours) * 3600.0
    amplitudes_0 = np.asarray(amplitudes, dtype=float) * np.exp(-np.pi * fs * delta / Qs)
    phases_0 = np.asarray(phases, dtype=float) + 2.0 * np.pi * fs * delta
    if gain is not None:
        amplitudes_0 = amplitudes_0 * np.abs(gain)
        phases_0 = phases_0 + np.angle(gain)
    phases_0 = np.angle(np.exp(1j * phases_0))

    model = np.zeros_like(t)
    for f, Q, amplitude, phase in zip(fs, Qs, amplitudes_0, phases_0):   # one signal at a time keeps memory at O(n)
        model += amplitude * np.exp(-np.pi * f * t / Q) * np.sin(2.0 * np.pi * f * t + phase)
    return model, amplitudes_0, phases_0


def get_linear_fit(t, d, fs, Qs, extra_basis=None, rank_tolerance=1e-12):
    """Amplitudes and phases of fixed (f, Q) by linear least squares on (t, d), with extra_basis (k, n)
    (e.g. the filter transients and nuisance signals) fitted alongside.

    The columns are scaled to unit norm and solved by SVD, discarding directions whose singular value is
    below rank_tolerance times the largest (minimum-norm solution), so near-duplicate signals (the same
    line reported by two subbands) share an amplitude instead of blowing up. Returns (model, amplitudes,
    phases): the fitted model on t (including the extra_basis part), and A, phi of
    A exp(-pi f t / Q) sin(2 pi f t + phi) at t = 0 of the record.
    """
    t = np.asarray(t, dtype=float)
    d = np.asarray(d, dtype=float)
    fs = jnp.asarray(fs, dtype=float)
    Qs = jnp.asarray(Qs, dtype=float)
    _, E = get_basis(jnp.asarray(t), fs, Qs)
    G = np.asarray(jnp.concatenate((jnp.real(E), jnp.imag(E))))   # (m, n): [cos * decay; sin * decay]
    if extra_basis is not None:
        G = np.concatenate((G, np.asarray(extra_basis, dtype=float)))
    norms = np.sqrt(np.sum(G ** 2, axis=1))
    norms = np.where(norms > 0, norms, 1.0)
    coefficients, *_ = np.linalg.lstsq((G / norms[:, None]).T, d, rcond=rank_tolerance)
    beta = coefficients / norms
    k = fs.shape[0]
    cosine_coefficients, sine_coefficients = beta[:k], beta[k:2 * k]    # any extra_basis coefficients follow
    amplitudes = np.sqrt(cosine_coefficients ** 2 + sine_coefficients ** 2)
    phases = np.arctan2(cosine_coefficients, sine_coefficients)
    return G.T @ beta, amplitudes, phases

def get_filter_bank(t_raw, d_raw, band_edges, sampling_rate, order=DEFAULT_FILTER_ORDER, core_gain=DEFAULT_CORE_GAIN, fit_edge_gain=DEFAULT_FIT_EDGE_GAIN, trim_seconds=DEFAULT_TRIM_SECONDS, downsample=True):
    """The record seen through the colonies' own filters, summed: the data of the marginal refit.

    Each colony filters the raw record with its own zero-phase bandpass (filter_data) and fits it
    exactly (its signals, its padding signals and its filter's transients). The sum of those filtered
    records is the record through the filter bank H_bank = sum_c H_c: still linear and time-invariant,
    so it is modelled exactly by the same pieces: each signal times the bank's complex gain (the sum of
    the colonies' gains, absorbed by its amplitude and phase), plus the union of the colonies' transient
    functions. Beyond the outermost cores the bank rolls off as steeply as the outer colonies' filters,
    whose fit bands (and padding signals) cover everything it passes, unlike a single wide bandpass.
    Returns (t, d, filter_bands, transient_basis): t from the front trim on (t = 0 there), downsampled
    for the top colony's fit band; filter_bands [(filter_min, filter_max), ...]; transient_basis (n, K)
    with the transients of every colony's filter on that grid (K = 32 per colony for order 8).
    """
    filter_bands, d_bank, t_bank = [], None, None
    for core_min, core_max in zip(band_edges[:-1], band_edges[1:]):
        filter_min, filter_max, _ = get_filter_band(float(core_min), float(core_max), sampling_rate, order, core_gain)
        filter_bands.append((filter_min, filter_max))
        t_c, d_c = filter_data(t_raw, d_raw, filter_min, filter_max, order=order, trim_seconds=trim_seconds)
        t_bank, d_bank = t_c, (d_c if d_bank is None else d_bank + d_c)
    top_min, top_max = filter_bands[-1]
    top_fit_max = get_fit_band(top_min, top_max, sampling_rate, order, fit_edge_gain)[1]
    decimation = get_decimation(sampling_rate, top_min, top_max, top_fit_max, order)[0] if downsample else 1
    t_bank, d_bank = t_bank[::decimation], d_bank[::decimation]
    transient_basis = np.concatenate([np.asarray(get_filter_transients(t_bank, filter_min, filter_max, sampling_rate, order).basis) for filter_min, filter_max in filter_bands], axis=1)
    return t_bank, d_bank, filter_bands, transient_basis

def get_filter_bank_gain(fs, Qs, filter_bands, sampling_rate, order=DEFAULT_FILTER_ORDER):
    """Complex gain of the summed filter bank (get_filter_bank) on each damped sinusoid: the sum of the
    colonies' zero-phase gains (get_filter_gain)."""
    return sum(get_filter_gain(fs, Qs, filter_min, filter_max, sampling_rate, order) for filter_min, filter_max in filter_bands)

# Evaluation (minor) ----------------------------------------------------------------------

def get_noise_variance(t, d, B, signals):
    fs, Qs = unpack_signals(signals)
    ks = jnp.pi * fs / Qs

    omegas = fs * 2.0 * jnp.pi
    
    n_signals = fs.shape[0]
    r = n_signals * 2
    m = n_signals * 2
    N = int(2 * t[-1] * B)

    arg = omegas[:, None] * t[None, :]
    decay = jnp.exp(-ks[:, None] * t[None, :])

    # Build the non-orthogonal model matrix G and its Gram matrix
    G = jnp.vstack((jnp.cos(arg) * decay, jnp.sin(arg) * decay))
    g = G @ G.T

    eigenvalues, eigenvectors = jnp.linalg.eigh(g)
    threshold = jnp.finfo(g.dtype).eps ** 0.5 * jnp.max(eigenvalues)
    eigenvalues = jnp.where(eigenvalues > threshold, eigenvalues, threshold)
    H = (eigenvectors / jnp.sqrt(eigenvalues)).T @ G
    h = H @ d
    

    sum_sq_data = jnp.sum(d ** 2)
    sum_sq_proj = jnp.sum(h ** 2)

    noise_variance = (1 / (N - m - 2)) * (sum_sq_data - sum_sq_proj)
    noise_variance = jnp.maximum(noise_variance, jnp.finfo(h.dtype).eps * sum_sq_data / (N - m - 2))
    return noise_variance

def get_snr(t, d, B, signals):
    fs, Qs = unpack_signals(signals)
    ks = jnp.pi * fs / Qs

    omegas = fs * 2.0 * jnp.pi
    
    n_signals = fs.shape[0]
    r = n_signals * 2
    m = n_signals * 2
    N = int(2 * t[-1] * B)

    arg = omegas[:, None] * t[None, :]
    decay = jnp.exp(-ks[:, None] * t[None, :])

    # Build the non-orthogonal model matrix G and its Gram matrix
    G = jnp.vstack((jnp.cos(arg) * decay, jnp.sin(arg) * decay))
    g = G @ G.T

    eigenvalues, eigenvectors = jnp.linalg.eigh(g)
    threshold = jnp.finfo(g.dtype).eps ** 0.5 * jnp.max(eigenvalues)
    eigenvalues = jnp.where(eigenvalues > threshold, eigenvalues, threshold)
    H = (eigenvectors / jnp.sqrt(eigenvalues)).T @ G
    h = H @ d

    sum_sq_data = jnp.sum(d ** 2)
    sum_sq_proj = jnp.sum(h ** 2)

    noise_variance = (1 / (N - m - 2)) * (sum_sq_data - sum_sq_proj)
    noise_variance = jnp.maximum(noise_variance, jnp.finfo(h.dtype).eps * sum_sq_data / (N - m - 2))

    snr = ((m / N) * (1 + ((1 / m) * sum_sq_proj / noise_variance))) ** (1 / 2)
    return snr

def get_phasor(t, d, signals, transients=None):
    """Amplitudes and phases (A, phi of A exp(-pi f t / Q) sin(2 pi f t + phi), at t = 0) of the
    f-sorted signals, from the same fit as get_model."""
    fs, Qs = unpack_signals(signals)
    c = get_projection_pieces(t, d, fs, Qs, transients)[2]
    cosine_coefficients, sine_coefficients = jnp.real(c), -jnp.imag(c)
    amplitudes = jnp.sqrt(cosine_coefficients ** 2 + sine_coefficients ** 2)
    phases = jnp.atan2(cosine_coefficients, sine_coefficients)
    return amplitudes, phases

def get_uncertainties(t, d, B, signals):
    fs, Qs = unpack_signals(signals)
    ks = jnp.pi * fs / Qs

    omegas = fs * 2.0 * jnp.pi
    
    n_signals = fs.shape[0]
    r = n_signals * 2
    m = n_signals * 2
    N = int(2 * t[-1] * B)

    arg = omegas[:, None] * t[None, :]
    decay = jnp.exp(-ks[:, None] * t[None, :])

    # Build the non-orthogonal model matrix G and its Gram matrix
    G = jnp.vstack((jnp.cos(arg) * decay, jnp.sin(arg) * decay))
    g = G @ G.T
    g = 0.5 * (g + g.T)

    eigenvalues, eigenvectors = jnp.linalg.eigh(g)
    threshold = jnp.finfo(g.dtype).eps ** 0.5 * jnp.max(eigenvalues)
    eigenvalues = jnp.where(eigenvalues > threshold, eigenvalues, threshold)
    H = (eigenvectors / jnp.sqrt(eigenvalues)).T @ G
    h = H @ d
    

    sum_sq_data = jnp.sum(d ** 2)
    sum_sq_proj = jnp.sum(h ** 2)

    noise_variance = (1 / (N - m - 2)) * (sum_sq_data - sum_sq_proj)
    noise_variance = jnp.maximum(noise_variance, jnp.finfo(h.dtype).eps * sum_sq_data / (N - m - 2))

    theta, unravel = ravel_pytree(signals)
    
    def objective(theta):
        return get_mean_sq_proj(t, d, B, unravel(theta))

    b = (-m / 2) * jax.hessian(objective)(theta)
    b = 0.5 * (b + b.T)

    b_eigenvalues, b_eigenvectors = jnp.linalg.eigh(b)
    threshold_b = jnp.finfo(b.dtype).eps ** 0.5 * jnp.max(b_eigenvalues)
    safe_b_eigenvalues = jnp.where(b_eigenvalues > threshold_b, b_eigenvalues, threshold_b)
    covariance = noise_variance * ((b_eigenvectors / safe_b_eigenvalues[None, :]) @ b_eigenvectors.T)
    variances = jnp.sqrt(jnp.diag(covariance))

    fs_unc = variances[::2]
    Qs_unc = variances[1::2]

    return fs_unc, Qs_unc

# Evaluation (all) ------------------------------------------------------------------------

def get_bretthorst_glob_ll(N, sum_sq_data, sum_sq_proj, rss, fisher, fs, Qs, f_min, f_max, Q_min, Q_max):
    """Bretthorst (1988) global likelihood log P(D | s signals), up to a model-independent constant.

    Built from quantities at the MAP. Priors:
      - orthonormal amplitudes ~ N(0, delta^2), delta ~ Jeffreys on a range of ratio R_delta;
      - each signal uniform in f on [f_min, f_max] and in log Q on [log Q_min, log Q_max], i.e.
        each normalized coordinate x = (x_omega, x_logQ) uniform on [-1, 1] (density 1/2);
        the s signals are exchangeable;
      - sigma ~ Jeffreys (R_sigma).
    Integrating amplitudes (prior evaluated at the projection), x (Laplace), then delta and sigma:

      log Z = [lgamma(m/2) - log 2 - log log R_delta - (m/2) log(P / 2)]          amplitudes, delta
            + sum_(lambda_i > lambda_min) [-log 2 + (1/2) log(2 pi) - (1/2) log lambda_i]   location (Occam)
            + log s!                                                              signal labellings
            + [lgamma((N-m-r)/2) - log 2 - log log R_sigma - ((N-m-r)/2) log(RSS / 2)]   sigma

    with m = 2s, P = projected energy, RSS = residual sum of squares, lambda_i the eigenvalues of
    b_x = -(1/2) Hessian of P in x coordinates (taken as the Gauss-Newton Fisher matrix
    J_perp^T J_perp, exact up to the residual term), and r = r_eff the number of determined
    directions. The location term is log(posterior width / prior width) per direction and does not
    depend on where a signal sits in the band.

    Effective rank: along an eigen-direction the posterior sd is sigma / sqrt(lambda_i), and the
    prior width is 2. The direction is determined (narrower than its prior) when
    sqrt(2 pi) sigma / sqrt(lambda_i) < 2, i.e. lambda_i > lambda_min = (pi / 2) sigma^2, with sigma^2 =
    RSS / (N - m) at the peak of the sigma integral. An undetermined direction integrates to the full
    prior mass (factor 1): it contributes 0 and brings no factor of sigma, so it is left out of r. The
    score is continuous as an eigenvalue crosses lambda_min. Nearly redundant signals therefore pay
    for their amplitudes but earn no volume from the directions the data cannot resolve.

    log s! counts the s! equivalent posterior modes (relabellings) that a single Laplace
    approximation misses. (2 pi)^(-N/2) is common to every model. All sums are raw sums over the samples; rescaling the data shifts log Z by
    -(N/2) log c for every model alike. Assumes each signal's posterior lies well inside the band.

    s = 0 (noise only): lgamma(N/2) - log 2 - log log R_sigma - (N/2) log(sum d^2 / 2).

    With filter transients (get_statistics), every quantity is that of the data with the transient span
    removed: N = 2BT - K, sum d^2 = sum d_perp^2, and P and RSS from the fit with the transients included.
    The transient amplitudes are common to every model, so their prior factor cancels between models.
    """
    n_signals = fs.shape[0]
    log_2 = jnp.log(2.0)
    log_log_R_sigma = jnp.log(jnp.log(BRETTHORST_RATIO_SIGMA))

    if n_signals == 0:
        return jsp.gammaln(N / 2) - log_2 - log_log_R_sigma - (N / 2) * jnp.log(rss / 2)

    m = 2 * n_signals

    if N - m <= 0:
        return -jnp.inf

    delta_term = jsp.gammaln(m / 2) - log_2 - jnp.log(jnp.log(BRETTHORST_RATIO_DELTA)) - (m / 2) * jnp.log(sum_sq_proj / 2)
    labelling_term = jsp.gammaln(n_signals + 1.0)

    # Fisher is in (f, Q), interleaved [f1, Q1, ...]; convert to x: b_x = J^T b J with
    # J = diag(df/dx_omega, dQ/dx_logQ) = diag(omega_halfwidth / 2 pi, Q log_Q_halfwidth).
    omega_halfwidth = jnp.pi * (f_max - f_min)
    log_Q_halfwidth = 0.5 * (jnp.log(Q_max) - jnp.log(Q_min))
    jacobian = jnp.stack((jnp.full_like(fs, omega_halfwidth / (2.0 * jnp.pi)), Qs * log_Q_halfwidth), axis=-1).ravel()
    fisher_x = fisher * jnp.outer(jacobian, jacobian)
    fisher_x = 0.5 * (fisher_x + fisher_x.T)

    # Eigen-directions in x itself (no Jacobi scaling, which would rotate them off the prior box).
    eigenvalues = jnp.linalg.eigvalsh(fisher_x)
    determined = eigenvalues > 0.5 * jnp.pi * rss / (N - m)
    r_eff = int(jnp.sum(determined))
    safe_eigenvalues = jnp.where(determined, eigenvalues, 1.0)
    location_term = jnp.sum(jnp.where(determined, -log_2 + 0.5 * jnp.log(2.0 * jnp.pi) - 0.5 * jnp.log(safe_eigenvalues), 0.0))

    dof = N - m - r_eff

    if dof <= 0:
        return -jnp.inf

    sigma_term = jsp.gammaln(dof / 2) - log_2 - log_log_R_sigma - (dof / 2) * jnp.log(rss / 2)

    return delta_term + location_term + labelling_term + sigma_term

def get_statistics(t, d, B, signals, f_min, f_max, Q_min, Q_max, max_condition=DEFAULT_MAX_CONDITION, transients=None, selection=DEFAULT_SELECTION):
    """Fit statistics at the given signals. Returns (log_prob, glob_ll, noise_variance, snr, k2, fs, Qs,
    fs_unc, Qs_unc, amplitudes, phases, covariance, vif, bic, score): glob_ll is Bretthorst's global
    likelihood, bic the BIC, and score the one named by selection (-inf for an invalid model).

    With transients, the K filter-transient functions Phi are fitted alongside with free amplitudes:
    everything is computed for the data and the signal basis with the transient span removed
    (d_perp = d - Phi Phi^T d, G_perp = G - G Phi Phi^T), with N = 2BT - K. The amplitudes are the same
    as those of the joint fit of signals and transients, the Fisher matrix has both the signal
    amplitudes and the transient span profiled out, and the VIF includes collinearity with the transients.
    """
    fs, Qs = unpack_signals(signals)
    n_signals = fs.shape[0]
    m = 2 * n_signals
    N = get_effective_samples(t, B, transients)
    n_free = len(d) - get_transient_count(transients)       # samples left once the transients are fitted
    d_perp = remove_transients(d, transients)
    sum_sq_data = jnp.sum(d_perp ** 2)
    safe_sum_sq_data = jnp.maximum(sum_sq_data, jnp.finfo(d.dtype).tiny)
    dof = N - m - 2
    safe_dof = jnp.maximum(dof, 1)

    if n_signals == 0:
        sum_sq_proj = jnp.asarray(0.0, dtype=d.dtype)
        rss = sum_sq_data
        fisher = jnp.empty((0, 0), dtype=d.dtype)
        residual_sq = (N / n_free) * sum_sq_data
        full_rank = True
        in_bounds = True
        k2 = jnp.asarray(1.0, dtype=d.dtype)
        amplitudes = jnp.empty((0,), dtype=d.dtype)
        phases = jnp.empty((0,), dtype=d.dtype)
        fs_unc = jnp.empty((0,), dtype=d.dtype)
        Qs_unc = jnp.empty((0,), dtype=d.dtype)
        covariance = jnp.empty((0, 0), dtype=d.dtype)
        vif = jnp.empty((0,), dtype=d.dtype)
    else:
        z, E = get_basis(t, fs, Qs)
        G = jnp.concatenate((jnp.real(E), jnp.imag(E)))   # (m, n): [cos * decay; sin * decay]
        g = G @ G.T
        g = 0.5 * (g + g.T)
        G_perp = G if transients is None else G - (G @ transients.basis) @ transients.basis.T

        k2 = jnp.asarray(get_basis_condition(t, jnp.stack((fs, Qs), axis=-1)), dtype=d.dtype)

        # Projection via Householder QR (backward stable; no eigendecomposition).
        G_qr = G_perp.T
        U, R = jnp.linalg.qr(G_qr, mode="reduced")
        Ud = U.T @ d_perp
        sum_sq_proj = jnp.sum(Ud ** 2)
        residual = d_perp - U @ Ud
        rss = jnp.sum(residual ** 2)                    # raw RSS over len(d) samples
        residual_sq = (N / n_free) * rss                # effective-N scaling, for BIC only
        diagonal = jnp.abs(jnp.diag(R))
        tolerance = jnp.finfo(G_qr.dtype).eps * max(G_qr.shape) * jnp.max(diagonal)
        full_rank = jnp.all(diagonal > tolerance)
        in_bounds = jnp.all((fs >= f_min) & (fs <= f_max) & (Qs >= Q_min) & (Qs <= Q_max))

        # Amplitudes: G_perp^T beta = U R beta = U U^T d_perp  =>  R beta = U^T d_perp (the same beta as in
        # the joint fit of signals and transients).
        beta = solve_triangular(R, Ud, lower=False)
        cosine_coefficients = beta[:n_signals]
        sine_coefficients = beta[n_signals:]
        amplitudes = jnp.sqrt(cosine_coefficients ** 2 + sine_coefficients ** 2)
        phases = jnp.atan2(cosine_coefficients, sine_coefficients)

        # Variance inflation factor per basis function: VIF_i = (g_perp^-1)_ii g_ii = ||row_i(R^-1)||^2 g_ii,
        # with g the signals' own Gram matrix, so a signal largely explained by the others or by the
        # transients is inflated. Per signal, report the worse of its cos/sin columns. VIF >> 10 means the
        # signal is not resolved.
        R_inv = solve_triangular(R, jnp.eye(m, dtype=R.dtype), lower=False)
        vif_basis = jnp.sum(R_inv ** 2, axis=1) * jnp.diag(g)
        vif = jnp.maximum(vif_basis[:n_signals], vif_basis[n_signals:])

        # Gauss-Newton / variable-projection Fisher matrix for (f, Q), amplitudes profiled out.
        # Model of signal j: mu_j = Re((a_j - i b_j) exp(z_j t)), so
        # d mu_j / d theta = Re((a_j - i b_j) t exp(z_j t) dz_j / d theta).
        dz_df = -jnp.pi / Qs + 2j * jnp.pi
        dz_dQ = jnp.pi * fs / Qs ** 2
        weights = (cosine_coefficients - 1j * sine_coefficients)[:, None] * t[None, :] * E
        dmu_df = jnp.real(weights * dz_df[:, None])
        dmu_dQ = jnp.real(weights * dz_dQ[:, None])
        J = jnp.stack((dmu_df, dmu_dQ), axis=1).reshape(m, -1).T   # (n, m), columns [f1, Q1, f2, Q2, ...]
        J_perp = remove_transients(J, transients)                    # remove the transient span ...
        J_perp = J_perp - U @ (U.T @ J_perp)                         # ... and the amplitude subspace (U is orthogonal to it)
        fisher = J_perp.T @ J_perp
        fisher = 0.5 * (fisher + fisher.T)

        # Invert in Jacobi-scaled coordinates. Fisher is PSD by construction, so a tiny
        # eigenvalue means a genuinely unidentifiable direction, not an off-mode artefact.
        fisher_scale = jnp.sqrt(jnp.maximum(jnp.diag(fisher), jnp.finfo(fisher.dtype).tiny))
        fisher_scaled = fisher / jnp.outer(fisher_scale, fisher_scale)
        f_eigenvalues, f_eigenvectors = jnp.linalg.eigh(fisher_scaled)
        f_floor = jnp.finfo(fisher.dtype).eps * jnp.maximum(jnp.max(f_eigenvalues), jnp.finfo(fisher.dtype).tiny)
        safe_f_eigenvalues = jnp.maximum(f_eigenvalues, f_floor)
        covariance_scaled = (f_eigenvectors / safe_f_eigenvalues[None, :]) @ f_eigenvectors.T

        # Posterior-consistent noise level: raw RSS over the effective degrees of freedom N = 2BT - K.
        posterior_variance = rss / safe_dof
        covariance = posterior_variance * covariance_scaled / jnp.outer(fisher_scale, fisher_scale)
        unc = jnp.sqrt(jnp.maximum(jnp.diag(covariance), 0.0))
        fs_unc = unc[::2]
        Qs_unc = unc[1::2]

    noise_variance = residual_sq / safe_dof
    noise_floor = jnp.finfo(d.dtype).eps * safe_sum_sq_data / safe_dof
    noise_variance = jnp.maximum(noise_variance, noise_floor)

    ratio = jnp.clip(sum_sq_proj / safe_sum_sq_data, 0.0, 1.0 - jnp.finfo(d.dtype).eps)
    log_prob = 0.5 * (m - N) * jnp.log(1.0 - ratio)   # = get_log_prob
    snr = jnp.where(m > 0, jnp.sqrt((m / jnp.maximum(N, 1)) * (1.0 + sum_sq_proj / (m * noise_variance))), 0.0)

    # BIC, as log L_max - (k / 2) log N (higher is better; -2x this is the usual BIC). Gaussian errors
    # over N = 2BT - K effective samples, maximized over the amplitudes and sigma^2 = RSS_eff / N:
    # log L_max = -(N / 2) (log(2 pi RSS_eff / N) + 1). k = 4 per signal (f, Q and two amplitudes); sigma
    # and the transient amplitudes are common to every model and left out.
    mean_sq_data = safe_sum_sq_data / n_free
    ml_variance = jnp.maximum(residual_sq / jnp.maximum(N, 1), jnp.finfo(d.dtype).eps * mean_sq_data)
    log_likelihood = -0.5 * N * jnp.log(2.0 * jnp.pi * ml_variance) - residual_sq / (2.0 * ml_variance)
    bic_score = log_likelihood - 2.0 * n_signals * jnp.log(jnp.maximum(N, 1))
    # A basis above max_condition is not a resolved model (a signal is a combination of the others).
    valid = (N > m + 2) & (residual_sq > 0) & (noise_variance > 0) & full_rank & in_bounds & (k2 <= max_condition)
    bic = jnp.where(valid, bic_score, -jnp.inf)

    # Bretthorst global likelihood (the default model-selection score; see DEFAULT_SELECTION).
    bretthorst = get_bretthorst_glob_ll(N, sum_sq_data, sum_sq_proj, rss, fisher, fs, Qs, f_min, f_max, Q_min, Q_max)
    bretthorst_valid = valid & (rss > 0) & ((n_signals == 0) | (sum_sq_proj > 0))
    glob_ll = jnp.where(bretthorst_valid & jnp.isfinite(bretthorst), bretthorst, -jnp.inf)

    if selection not in SCORE_NAMES:
        raise ValueError(f"selection must be one of {sorted(SCORE_NAMES)}, not {selection!r}")
    score = glob_ll if selection == "bretthorst" else bic

    return log_prob, glob_ll, noise_variance, snr, k2, fs, Qs, fs_unc, Qs_unc, amplitudes, phases, covariance, vif, bic, score

# Plotting --------------------------------------------------------------------------------

def save_iteration_diagnostics(path, signals, noise_variance, snr, log_prob, glob_ll, bic, k2):
    diagnostic_path = Path(path)
    diagnostic_path.mkdir(parents=True, exist_ok=True)
    csv_path = diagnostic_path / "iteration_diagnostics.csv"
    write_header = not csv_path.exists()

    with csv_path.open("a", newline="") as file:
        writer = csv.writer(file)
        if write_header:
            writer.writerow(["Signals", "Noise Variance", "SNR", "Probability", "Global Likelihood (Bretthorst)", "BIC", "2-norm"])
        writer.writerow([
            len(signals),
            float(noise_variance),
            float(snr),
            float(log_prob),
            float(glob_ll),
            float(bic),
            float(k2),
        ])

def save_nuts_diagnostics(path, diagnostics, fs_unc, Qs_unc):
    """Write sampler summary and per-signal posterior diagnostics.

    Rows are ordered by posterior-sorted frequency; fs_unc/Qs_unc (Fisher, at the MAP) are
    also f-sorted, so rows line up unless the MAP reorders neighbouring signals.
    """
    diagnostic_path = Path(path)
    diagnostic_path.mkdir(parents=True, exist_ok=True)

    summary_keys = ["chains", "draws_per_chain", "divergent", "divergent_fraction", "max_tree_depth_fraction", "mean_accept_prob"]

    with (diagnostic_path / "nuts_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Quantity", "Value"])
        writer.writerows((key, diagnostics[key]) for key in summary_keys)

    fs_unc = np.asarray(fs_unc)
    Qs_unc = np.asarray(Qs_unc)
    n_signals = len(diagnostics["f_mean"])

    if fs_unc.shape[0] != n_signals:
        fs_unc = np.full(n_signals, np.nan)
        Qs_unc = np.full(n_signals, np.nan)

    with (diagnostic_path / "nuts_signals.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Posterior Frequency Mean", "Posterior Frequency SD", "Bretthorst Frequency SD (full-band sigma)", "ESS Frequency", "R-hat Frequency",
            "Posterior Q Mean", "Posterior Q SD", "Bretthorst Q SD (full-band sigma)", "ESS log Q", "R-hat log Q",
        ])
        writer.writerows(zip(
            diagnostics["f_mean"], diagnostics["f_sd"], fs_unc, diagnostics["ess_f"], diagnostics["rhat_f"],
            diagnostics["Q_mean"], diagnostics["Q_sd"], Qs_unc, diagnostics["ess_log_Q"], diagnostics["rhat_log_Q"],
        ))

def print_nuts_diagnostics(diagnostics, tag=""):
    total_draws = diagnostics["chains"] * diagnostics["draws_per_chain"]
    rhat = np.concatenate((diagnostics["rhat_f"], diagnostics["rhat_log_Q"]))
    ess = np.concatenate((diagnostics["ess_f"], diagnostics["ess_log_Q"]))

    prefix = f"{tag} " if tag else ""

    print(
        f"{prefix}NUTS diagnostics:",
        f"{diagnostics['chains']} chain(s) x {diagnostics['draws_per_chain']} draws;",
        f"divergent {diagnostics['divergent']}/{total_draws} ({100 * diagnostics['divergent_fraction']:.1f}%);",
        f"max tree depth hit {100 * diagnostics['max_tree_depth_fraction']:.1f}%;",
        f"mean accept prob {diagnostics['mean_accept_prob']:.3f}",
        flush=True,
    )

    if np.any(np.isfinite(rhat)):
        print(f"{prefix}  split R-hat max {np.nanmax(rhat):.3f}; parameters with R-hat > 1.01: {int(np.sum(rhat > 1.01))}/{rhat.size}", flush=True)
    if np.any(np.isfinite(ess)):
        print(f"{prefix}  ESS min {np.nanmin(ess):.1f}; parameters with ESS < 100: {int(np.sum(ess < 100))}/{ess.size}", flush=True)

    print("", flush=True)

def save_signal_diagnostics(path, fs, Qs, fs_unc, Qs_unc, amplitudes, phases, vif, extra_columns=None):
    """extra_columns: optional {header: per-signal values} appended after the standard columns."""
    diagnostic_path = Path(path)
    diagnostic_path.mkdir(parents=True, exist_ok=True)
    csv_path = diagnostic_path / f"signals_iteration_{len(fs)}.csv"
    extra_columns = extra_columns or {}

    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Frequency", "Frequency Uncertainty", "Quality Factor", "Quality Factor Uncertainty", "Amplitude", "Phase", "VIF"] + list(extra_columns))
        writer.writerows(zip(fs, fs_unc, Qs, Qs_unc, amplitudes, phases, vif, *extra_columns.values()))

def empty_marginal(summary):
    """Marginal record of a colony that keeps no signals."""
    empty = np.empty(0)
    return {"fs": empty, "Qs": empty, "fs_unc": empty, "Qs_unc": empty, "amplitudes": empty, "phases": empty, "vif": empty, "filter_gain": empty, "covariance": np.empty((0, 0)),
            "padding_fs": empty, "padding_Qs": empty, "summary": summary}

def make_marginal(summary, owned, fs, Qs, fs_unc, Qs_unc, amplitudes, phases, vif, covariance):
    """A colony's own statistics for the signals it keeps (owned: mask over the f-sorted statistics).

    Values are taken as the colony computed them, except that amplitudes and phases are corrected
    for the colony's filter: the fit sees each signal through the bandpass, scaled by |G| and shifted
    by arg G (get_filter_gain), so A / |G| and phi - arg G describe the unfiltered signal. Without the
    correction, amplitudes near core edges are low by up to 1 - core_gain. |G| is kept as filter_gain.
    Amplitudes and phases are on the colony's own clock (t = 0 at the end of its trim,
    summary['start_hours'] on the raw clock), which differs between colonies;
    shift_marginals_to_reference puts them on a common clock.
    """
    index = np.nonzero(np.asarray(owned))[0]
    parameter_index = interleaved_indices(index)
    kept_fs = np.asarray(fs, dtype=float)[index]
    kept_Qs = np.asarray(Qs, dtype=float)[index]
    gain = get_filter_gain(kept_fs, kept_Qs, summary["filter_min"], summary["filter_max"], summary["sampling_rate"], summary["filter_order"])

    return {
        "fs": kept_fs,
        "Qs": kept_Qs,
        "fs_unc": np.asarray(fs_unc)[index],
        "Qs_unc": np.asarray(Qs_unc)[index],
        "amplitudes": np.asarray(amplitudes, dtype=float)[index] / np.abs(gain),
        "phases": np.angle(np.exp(1j * (np.asarray(phases, dtype=float)[index] - np.angle(gain)))),
        "filter_gain": np.abs(gain),
        "vif": np.asarray(vif)[index],
        "covariance": np.asarray(covariance)[np.ix_(parameter_index, parameter_index)],
        "summary": summary,
    }

def append_marginals(marginals):
    """Append colony marginal records (in subband order); the covariance is block-diagonal."""
    keys = ["fs", "Qs", "fs_unc", "Qs_unc", "amplitudes", "phases", "vif", "filter_gain"]
    appended = {key: np.concatenate([np.asarray(marginal[key], dtype=float).reshape(-1) for marginal in marginals]) for key in keys}
    appended["subband"] = np.concatenate([np.full(len(marginal["fs"]), marginal["summary"]["subband"], dtype=int) for marginal in marginals])

    size = 2 * len(appended["fs"])
    covariance = np.zeros((size, size))
    position = 0
    for marginal in marginals:
        block = np.asarray(marginal["covariance"])
        covariance[position:position + block.shape[0], position:position + block.shape[0]] = block
        position += block.shape[0]
    appended["covariance"] = covariance

    return appended

def shift_marginals_to_reference(marginals, reference_hours=None):
    """Express every colony's amplitudes and phases at one common time.

    Each colony fits A exp(-pi f t / Q) sin(2 pi f t + phi) with t = 0 at the end of its own trim
    (start_hours on the raw clock). At a later reference time, Delta = reference - start >= 0:

        A_ref = A exp(-pi f Delta / Q),   phi_ref = phi + 2 pi f Delta  (wrapped to (-pi, pi]),

    the same signal written on the shared clock. The default reference is the latest start, i.e.
    the subband that trimmed the most, so every colony's record covers it. Frequencies, Qs and their
    covariance are unchanged. Modifies the marginals in place and returns the reference (hours).
    """
    if reference_hours is None:
        reference_hours = max(float(marginal["summary"]["start_hours"]) for marginal in marginals)
    for marginal in marginals:
        delta = (reference_hours - float(marginal["summary"]["start_hours"])) * 3600.0
        fs = np.asarray(marginal["fs"], dtype=float)
        Qs = np.asarray(marginal["Qs"], dtype=float)
        marginal["amplitudes"] = np.asarray(marginal["amplitudes"], dtype=float) * np.exp(-np.pi * fs * delta / Qs)
        marginal["phases"] = np.angle(np.exp(1j * (np.asarray(marginal["phases"], dtype=float) + 2.0 * np.pi * fs * delta)))
        marginal["summary"]["reference_hours"] = reference_hours
    return reference_hours

def save_subband_summary(path, summaries):
    diagnostic_path = Path(path)
    diagnostic_path.mkdir(parents=True, exist_ok=True)
    columns = [
        ("Subband", "subband"), ("Core Min (Hz)", "core_min"), ("Core Max (Hz)", "core_max"),
        ("Filter Min (Hz)", "filter_min"), ("Filter Max (Hz)", "filter_max"), ("Fit Min (Hz)", "fit_min"), ("Fit Max (Hz)", "fit_max"),
        ("Amplitude Kept at Core Edges", "core_edge_gain"), ("Trim (h)", "trim_hours"), ("Record Start (h)", "start_hours"),
        ("Reference Time (h)", "reference_hours"), ("Statistical Bandwidth B_eff (Hz)", "bandwidth"),
        ("Effective Samples N", "effective_samples"), ("Selected Signals", "selected"),
        ("Kept Signals", "kept"), ("Global Likelihood (Bretthorst)", "glob_ll"), ("BIC", "bic"),
        ("Noise Scale v", "noise_scale"),
    ]

    with (diagnostic_path / "subband_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([header for header, _ in columns])
        for summary in summaries:
            writer.writerow([summary.get(key, "") for _, key in columns])

def plot_probability_surface(title, path, probability_surface):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    f_space, Q_space, log_prob_space = probability_surface
    # Unresolvable (novelty-masked) candidates are -inf; leave them blank.
    log_prob_space = np.ma.masked_invalid(np.asarray(log_prob_space).T)

    fig, ax = plt.subplots(figsize=(12, 8))

    heatmap = ax.pcolormesh(f_space, Q_space, log_prob_space, shading="auto", cmap="Grays")

    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Quality Factor (Q)")
    ax.set_title(title)

    colorbar = fig.colorbar(heatmap, ax=ax)
    colorbar.set_label("Log Probability")

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

    return

def plot_signal_space(title, path, fs, Qs, fs_unc, Qs_unc, core_edges=None, f_range=None, edges_label="Core band edges", filter_edges=None):
    """core_edges: frequencies drawn as vertical lines (a colony's core band, or the subband
    boundaries); the region of f_range outside the outermost core edges is shaded as padding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fs = np.asarray(fs)
    Qs = np.asarray(Qs)
    fs_unc = np.asarray(fs_unc)
    Qs_unc = np.asarray(Qs_unc)

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.set_yscale("log")
    ax.scatter(fs, Qs, color="red", s=10, zorder=3, label="Signals")

    signal_ylim = ax.get_ylim()

    for f, q, f_unc, q_unc in zip(fs, Qs, fs_unc, Qs_unc):
        for sigma, alpha in ((3.0, 0.06), (2.0, 0.12), (1.0, 0.22)):
            ellipse = Ellipse(xy=(f, q), width=2.0 * sigma * f_unc, height=2.0 * sigma * q_unc, facecolor="red", edgecolor="red", alpha=alpha, linewidth=0.8)
            ax.add_patch(ellipse)

    ax.set_ylim(signal_ylim)

    if f_range is not None:
        ax.set_xlim(*f_range)

    draw_core_edges(ax, core_edges, edges_label, filter_edges)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Quality Factor (Q)")
    ax.set_title(title)

    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

    return

def plot_time_series(title, path, t, d, signals=None, model=None, transients=None):
    """With signals, the model is refitted to d (amplitudes by least squares, with the filter transients
    when given) unless model is given."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if signals is not None:
        fig, (ax, ax_resid) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

        if model is None:
            model = get_model(t, d, signals, transients)

        ax.plot(t, d, color="black", label="Data")
        ax.plot(t, model, color="red", label="Model", alpha=0.7)
        ax.set_ylabel("Intensity")
        ax.legend()

        ax_resid.plot(t, d - model, color="blue", linewidth=0.9, label="Residual")
        ax_resid.axhline(0, color="gray", linewidth=0.8)
        ax_resid.set_ylabel("Residual")
        ax_resid.set_xlabel("Time (s)")
    else:
        fig, ax = plt.subplots(figsize=(12, 8))

        ax.plot(t, d, color="black", label="Data")
        ax.set_ylabel("Intensity")
        ax.set_xlabel("Time (s)")

    ax.set_xlim(t[0], t[-1])
    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

    return

# TODO: Inspect covariance plotting
CORRELATION_COLORS = ["#174a8b", "#2a78d6", "#f0efec", "#e34948", "#a3201f"]   # blue <-> red, neutral gray midpoint
INK_PRIMARY, INK_SECONDARY, GRID_COLOR = "#0b0b0b", "#52514e", "#dcdad5"
MAX_MATRIX_SIGNALS = 40       # largest matrix (2 x 40 parameters) that stays readable with one label per signal
MAX_COUPLING_SIGNALS = 80     # coupling matrix has one cell per signal, so it stays readable to about twice that
COUPLING_COLORS = ["#f7f6f3", "#c9ddf3", "#7fb0e8", "#2a78d6", "#174a8b"]   # one hue, light -> dark (magnitude)
MATRIX_WINDOW_OVERLAP = 10    # signals shared by consecutive windows when a large matrix is split
ARC_THRESHOLD = 0.3           # pairs drawn in the overview's correlation panel
MAX_ARCS = 3000

def get_correlation(covariance):
    """Correlation from covariance; rows whose variance is not finite and positive are NaN."""
    covariance = np.asarray(covariance, dtype=float)
    std = np.sqrt(np.clip(np.diag(covariance), 0, None))
    denominator = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.divide(covariance, denominator, out=np.full(covariance.shape, np.nan), where=np.isfinite(denominator) & (denominator > 0))
    return np.clip(correlation, -1.0, 1.0), std

def style_axis(ax):
    ax.grid(True, color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.yaxis.label.set_color(INK_PRIMARY)
    ax.xaxis.label.set_color(INK_PRIMARY)

def plot_covariance(title, path, signals, covariance, groups=None, edges=None):
    """Uncertainty and correlation plots that stay readable for any number of signals.

    covariance follows get_statistics: f-sorted signals, interleaved [f1, Q1, f2, Q2, ...]. Writes
      path                      overview against frequency: sigma_f, sigma_Q / Q, and arcs joining
                                pairs of signals with |correlation| >= ARC_THRESHOLD (apex height =
                                |correlation|, colour = sign). A signal's own f-Q correlation is set
                                to 0 throughout: f and Q are the two parts of one complex frequency
                                and are essentially uncorrelated at the optimum (corr ~ 1 / 2Q);
      <stem>_coupling.png       coupling between whole signals: the Frobenius norm of each signal pair's
                                2 x 2 correlation block (f-f, f-Q, Q-f, Q-Q), one cell per pair; split
                                like the matrix below if there are more than MAX_COUPLING_SIGNALS;
      <stem>_matrix.png         the correlation matrix, if there are at most MAX_MATRIX_SIGNALS signals;
      <stem>_matrix/*.png       otherwise one matrix per group (e.g. subband; the marginal covariance is
                                block-diagonal by subband) or overlapping windows of consecutive signals.
    groups: optional per-signal labels (e.g. subband numbers). edges: optional frequencies (Hz) drawn as
    vertical lines (subband or core edges). Covariance is not plotted directly: f (Hz) and Q differ by
    ~10 orders of magnitude, so its information is shown as the standard deviations and correlations.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    covariance = np.asarray(covariance, dtype=float)
    fs = np.sort(np.asarray(signals, dtype=float).reshape(-1, 2)[:, 0])
    Qs_sorted = np.asarray(signals, dtype=float).reshape(-1, 2)[np.argsort(np.asarray(signals, dtype=float).reshape(-1, 2)[:, 0]), 1]
    n = len(fs)
    if n == 0 or covariance.shape != (2 * n, 2 * n):
        return

    correlation, std = get_correlation(covariance)
    sigma_f, sigma_Q = std[0::2], std[1::2]
    # Shown values: self-correlation 1 on the diagonal and 0 for each signal's own f-Q term
    # (corr(f, Q) ~ 1 / 2Q at the optimum: f and Q are the two parts of one complex frequency).
    within = np.arange(0, 2 * n, 2)
    correlation[within, within + 1] = correlation[within + 1, within] = 0.0
    np.fill_diagonal(correlation, 1.0)
    pair = np.nanmax(np.abs(correlation.reshape(n, 2, n, 2)), axis=(1, 3)) if n > 1 else np.zeros((1, 1))
    signed = correlation.reshape(n, 2, n, 2)
    np.fill_diagonal(pair, np.nan)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("correlation", CORRELATION_COLORS)
    cmap.set_bad("#ffffff")

    plot_correlation_overview(title, path, fs, Qs_sorted, sigma_f, sigma_Q, pair, signed, cmap, edges)

    # Coupling between whole signals: Frobenius norm of each 2 x 2 correlation block.
    blocks_2x2 = correlation.reshape(n, 2, n, 2).transpose(0, 2, 1, 3)              # [i, j] -> 2 x 2 block
    coupling = np.sqrt(np.nansum(blocks_2x2 ** 2, axis=(2, 3)))
    coupling_cmap = matplotlib.colors.LinearSegmentedColormap.from_list("coupling", COUPLING_COLORS)

    groups = None if groups is None else np.asarray(groups)
    if groups is not None and len(groups) == n:
        blocks = [(f"group_{group}", np.nonzero(groups == group)[0]) for group in np.unique(groups)]
    else:
        blocks = [(None, np.arange(n))]

    def windows(members, size):
        step = size - MATRIX_WINDOW_OVERLAP
        starts = [0] if len(members) <= size else list(range(0, len(members) - MATRIX_WINDOW_OVERLAP, step))
        return [members[start:start + size] for start in starts]

    def heading(kind, name, window):
        label = f"{1e3 * fs[window[0]]:.4f}-{1e3 * fs[window[-1]]:.4f} mHz"
        return f"{title}: {kind}, {'subband ' + name.split('_', 1)[1] + ', ' if name is not None else ''}signals {window[0] + 1}-{window[-1] + 1} ({label})"

    def fresh_dir(directory):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        return directory

    if n <= MAX_COUPLING_SIGNALS:
        plot_coupling_matrix(f"{title}: signal coupling", path.with_name(f"{path.stem}_coupling{path.suffix}"), fs, coupling, np.arange(n), coupling_cmap)
    else:
        coupling_dir = fresh_dir(path.with_name(f"{path.stem}_coupling"))
        for name, members in blocks:
            for window in windows(members, MAX_COUPLING_SIGNALS):
                prefix = f"{name}_" if name is not None else ""
                plot_coupling_matrix(heading("signal coupling", name, window), coupling_dir / f"{prefix}signals_{window[0] + 1:03d}-{window[-1] + 1:03d}{path.suffix}", fs[window], coupling[np.ix_(window, window)], window, coupling_cmap)

    if n <= MAX_MATRIX_SIGNALS:
        plot_correlation_matrix(f"{title}: correlation matrix", path.with_name(f"{path.stem}_matrix{path.suffix}"), fs, correlation, np.arange(n), cmap)
        return

    matrix_dir = fresh_dir(path.with_name(f"{path.stem}_matrix"))
    for name, members in blocks:
        for window in windows(members, MAX_MATRIX_SIGNALS):
            prefix = f"{name}_" if name is not None else ""
            parameters = np.ravel(np.column_stack((2 * window, 2 * window + 1)))
            plot_correlation_matrix(heading("correlation matrix", name, window), matrix_dir / f"{prefix}signals_{window[0] + 1:03d}-{window[-1] + 1:03d}{path.suffix}", fs[window], correlation[np.ix_(parameters, parameters)], window, cmap)

def plot_correlation_overview(title, path, fs, Qs, sigma_f, sigma_Q, pair, signed, cmap, edges=None):
    f_mhz = 1e3 * fs
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [1, 1, 2]})
    ax_f, ax_Q, ax_pair = axes
    marker = dict(marker="o", markersize=3, linestyle="none", color=CORRELATION_COLORS[1])

    with np.errstate(divide="ignore", invalid="ignore"):
        ax_f.plot(f_mhz, 1e6 * sigma_f, **marker)
        ax_Q.plot(f_mhz, 100 * sigma_Q / Qs, **marker)
    ax_f.set_yscale("log")
    ax_f.set_ylabel("$\\sigma_f$ (µHz)")
    ax_Q.set_yscale("log")
    ax_Q.set_ylabel("$\\sigma_Q / Q$ (%)")

    # Arcs between correlated signals: apex at |correlation| (strongest of the four f/Q combinations),
    # colour by its sign. Weak pairs are omitted; ticks along the bottom mark every signal.
    n = len(fs)
    ii, jj = np.nonzero(np.triu(np.nan_to_num(pair, nan=0.0) >= ARC_THRESHOLD, k=1))
    strength = pair[ii, jj]
    keep = np.argsort(strength)[-MAX_ARCS:]                                       # strongest drawn last, on top
    theta = np.linspace(0, np.pi, 40)
    for index in keep:
        i, j = ii[index], jj[index]
        block = signed[i, :, j, :]
        value = block.flat[np.nanargmax(np.abs(block))]
        x0, x1 = f_mhz[i], f_mhz[j]
        x = 0.5 * (x0 + x1) - 0.5 * (x1 - x0) * np.cos(theta)
        y = abs(value) * np.sin(theta)
        ax_pair.plot(x, y, color=cmap(0.5 + 0.5 * value), linewidth=0.4 + 1.6 * abs(value), alpha=0.85)
    ax_pair.plot(f_mhz, np.zeros(n), marker="|", markersize=8, linestyle="none", color=INK_SECONDARY)
    ax_pair.set_ylim(0, 1.05)
    ax_pair.set_ylabel(f"|corr| between signals\n(pairs ≥ {ARC_THRESHOLD})")
    ax_pair.set_xlabel("Frequency (mHz)")
    handles = [matplotlib.lines.Line2D([], [], color=cmap(0.95), linewidth=1.6, label="positive"),
               matplotlib.lines.Line2D([], [], color=cmap(0.05), linewidth=1.6, label="negative")]
    ax_pair.legend(handles=handles, loc="upper right", frameon=False, fontsize=8, title="sign", title_fontsize=8)
    if len(ii) == 0:
        ax_pair.text(0.5, 0.5, f"no pair reaches |corr| {ARC_THRESHOLD}", transform=ax_pair.transAxes, ha="center", color=INK_SECONDARY)

    for ax in axes:
        style_axis(ax)
        if edges is not None:
            for edge in np.asarray(edges, dtype=float):
                ax.axvline(1e3 * edge, color=INK_SECONDARY, linewidth=0.6, linestyle=":", alpha=0.7)
    pad = 0.01 * max(f_mhz[-1] - f_mhz[0], 1e-6)
    ax_pair.set_xlim(f_mhz[0] - pad, f_mhz[-1] + pad)

    fig.suptitle(f"{title}: uncertainty and correlation ({n} signals)", color=INK_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def plot_correlation_matrix(title, path, fs, correlation, numbers, cmap):
    """Correlation matrix for up to MAX_MATRIX_SIGNALS signals, each signal's f and Q kept together.

    The diagonal is 1 (self-correlation) and each signal's own f-Q term is 0, both on the colour scale.
    Rows and columns are labelled once per signal by number and frequency; thin lines separate signals.
    """
    n = len(fs)
    shown = np.array(correlation, dtype=float)
    size = 2 * n
    side = min(16, max(6, 0.16 * size + 3))
    fig, ax = plt.subplots(figsize=(side + 1.5, side))
    image = ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    for boundary in np.arange(2, size, 2) - 0.5:
        ax.axhline(boundary, color="#ffffff", linewidth=0.8)
        ax.axvline(boundary, color="#ffffff", linewidth=0.8)
    labels = [f"{number + 1}: {1e3 * f:.4f}" for number, f in zip(numbers, fs)]
    centres = np.arange(0, size, 2) + 0.5
    ax.set_xticks(centres, labels=labels, rotation=90, fontsize=7)
    ax.set_yticks(centres, labels=labels, fontsize=7)
    ax.tick_params(length=0, colors=INK_SECONDARY)
    if size <= 24:                                                               # values only where they fit
        for (row, column), value in np.ndenumerate(shown):
            if np.isfinite(value) and abs(value) >= 0.2 and row != column:
                ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=6, color=INK_PRIMARY)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    colorbar.set_label("Correlation", color=INK_PRIMARY)
    ax.set_xlabel("Signal: frequency (mHz); each signal spans f then Q. Diagonal = 1; a signal's own f-Q term = 0", color=INK_PRIMARY)
    ax.set_title(title, color=INK_PRIMARY, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def plot_coupling_matrix(title, path, fs, coupling, numbers, cmap):
    """One cell per signal pair: ||C_ij||_F, the Frobenius norm of their 2 x 2 correlation block.

    0 = uncoupled; 1 = one parameter pair fully correlated; 2 = all four fully correlated (the maximum).
    The diagonal (a signal with itself: the 2 x 2 identity) is sqrt(2), on the colour scale.
    """
    n = len(fs)
    shown = np.array(coupling, dtype=float)
    side = min(16, max(6, 0.16 * n + 3))
    fig, ax = plt.subplots(figsize=(side + 1.5, side))
    image = ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    labels = [f"{number + 1}: {1e3 * f:.4f}" for number, f in zip(numbers, fs)]
    ax.set_xticks(np.arange(n), labels=labels, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(n), labels=labels, fontsize=7)
    ax.tick_params(length=0, colors=INK_SECONDARY)
    if n <= 16:
        for (row, column), value in np.ndenumerate(shown):
            if np.isfinite(value) and value >= 0.2 and row != column:
                ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=6, color="#ffffff" if value > 1.2 else INK_PRIMARY)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    colorbar.set_label("Coupling $\\|C_{ij}\\|_F$ (0 to 2)", color=INK_PRIMARY)
    ax.set_xlabel("Signal: frequency (mHz). Each cell: Frobenius norm of the pair's 2 x 2 (f, Q) correlation block. Diagonal = sqrt(2)", color=INK_PRIMARY)
    ax.set_title(title, color=INK_PRIMARY, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def draw_core_edges(ax, core_edges, label="Core band edges", filter_edges=None):
    """Solid lines at the core-band edges with everything outside them shaded (not kept), and
    dashed lines at the filter-band edges when given."""
    if core_edges is None or len(core_edges) == 0:
        return

    edges = np.sort(np.asarray(core_edges, dtype=float))
    x_min, x_max = ax.get_xlim()

    if x_min < edges[0]:
        ax.axvspan(x_min, edges[0], color="grey", alpha=0.12, linewidth=0, label="Outside core (not kept)")
    if x_max > edges[-1]:
        ax.axvspan(edges[-1], x_max, color="grey", alpha=0.12, linewidth=0, label="Outside core (not kept)" if x_min >= edges[0] else None)

    for index, edge in enumerate(edges):
        ax.axvline(edge, color="green", linestyle="-", linewidth=0.9, alpha=0.8, label=label if index == 0 else None)

    if filter_edges is not None:
        for index, edge in enumerate(filter_edges):
            ax.axvline(edge, color="dimgrey", linestyle="--", linewidth=0.9, alpha=0.9, label="Filter band edges" if index == 0 else None)

    ax.set_xlim(x_min, x_max)
    ax.legend()

def plot_fourier_space(title, path, t, d, f_min, f_max, signals=None, edges_init=None, band_edges=None, core_edges=None, edges_label="Core band edges", filter_edges=None, model=None, amplitudes=None, phases=None, transients=None):
    """With signals, amplitudes are refitted to d unless model, amplitudes and phases (at t = 0, in the
    order of signals) are given."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    f, p = get_fft(t, d, f_min, f_max)
    outputs = [(path, None)]

    if signals is not None:
        if model is None or amplitudes is None or phases is None:
            model = get_model(t, d, signals, transients)
            amplitudes, phases = get_phasor(t, d, signals, transients)
            fs, Qs = unpack_signals(signals)
        else:
            fs, Qs = unpack_signals(signals, sort=False)
        ks = jnp.pi * fs / Qs

        lorentzian_p = get_model_fourier(f, fs, ks, amplitudes, phases)
        _, fft_p = get_fft(t, model, f_min, f_max)

        outputs = [
            (path.with_name(f"fourier_space_{len(signals)}_lorentzian{path.suffix}"), lorentzian_p),
            (path.with_name(f"fourier_space_{len(signals)}_fft{path.suffix}"), fft_p),
        ]

    for output_path, model_p in outputs:
        fig, ax = plt.subplots(figsize=(12, 8))

        ax.plot(f, abs(p), color="black", label="Data", linewidth=0.9)
        ax.set_xlim(f[0], f[-1])
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Amplitude")
        ax.set_title(title)

        if model_p is not None:
            ax.plot(f, abs(model_p), color="red", alpha=0.8, label="Model", linewidth=0.9)
            residual = abs(p) - abs(model_p)
            ax.plot(f, residual, color="blue", alpha=0.6, label="Residual", linewidth=0.9)

            ymin, ymax = ax.get_ylim()
            ymin_val = -jnp.abs(jnp.min(residual)) * 100
            ymax_val = jnp.abs(jnp.max(residual)) * 100
            ax.vlines(fs, ymin_val, ymax_val, color="red", linestyle="--", alpha=0.15, linewidth=0.4)
            ax.set_ylim(ymin, ymax)
            ax.legend()

        if edges_init is not None:
            for edge in edges_init:
                ax.axvline(edge, color="red", linestyle="--")

        if band_edges is not None:
            for edge in band_edges:
                ax.axvline(edge, color="blue", linestyle="--")

        draw_core_edges(ax, core_edges, edges_label, filter_edges)

        fig.tight_layout()
        fig.savefig(output_path, dpi=300)
        plt.close(fig)

SUBBAND_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

def plot_filter_responses(path, band_edges, f_min, f_max, sampling_rate, filter_order, core_gain, fit_edge_gain):
    """Zero-phase amplitude gain |H|^2 of every subband filter over the full band, linear and in dB.

    Solid grey lines: core (subband) boundaries. Dotted lines: the core_gain target (linear panel)
    and the fit_edge_gain target (dB panel), where each fit band ends. Colored
    brackets above the curves: each subband's fit band. Dashed black: the full-band filter.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    band_edges = np.asarray(band_edges, dtype=float)
    n_subbands = len(band_edges) - 1

    bands = []
    for ind in range(n_subbands):
        core_min, core_max = float(band_edges[ind]), float(band_edges[ind + 1])
        filter_min, filter_max, edge_gain = get_filter_band(core_min, core_max, sampling_rate, filter_order, core_gain)
        fit_min, fit_max = get_fit_band(filter_min, filter_max, sampling_rate, filter_order, fit_edge_gain)
        bands.append((core_min, core_max, filter_min, filter_max, fit_min, fit_max, edge_gain))

    full_filter_min, full_filter_max, _ = get_filter_band(f_min, f_max, sampling_rate, filter_order, core_gain)
    x_min = 0.9 * min(band[4] for band in bands)
    x_max = 1.05 * max(band[5] for band in bands)
    frequencies = np.linspace(x_min, x_max, 6000)

    def gain(low, high):
        sos = butter(filter_order, [low, high], btype="bandpass", fs=sampling_rate, output="sos")
        _, response = sosfreqz(sos, worN=frequencies, fs=sampling_rate)
        return np.abs(response) ** 2

    fig, (ax_linear, ax_db) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    mhz = frequencies * 1e3

    for ind, (core_min, core_max, filter_min, filter_max, fit_min, fit_max, edge_gain) in enumerate(bands):
        color = SUBBAND_COLORS[ind % len(SUBBAND_COLORS)]
        response = gain(filter_min, filter_max)
        label = f"Subband {ind + 1}: core {1e3 * core_min:.2f}-{1e3 * core_max:.2f} mHz ({edge_gain:.3f} at core edges)"
        ax_linear.plot(mhz, response, color=color, linewidth=2, label=label)
        ax_db.plot(mhz, 20 * np.log10(np.maximum(response, 1e-12)), color=color, linewidth=2)
        bracket_y = 1.10 + 0.05 * (ind % 2)
        ax_linear.plot([1e3 * fit_min, 1e3 * fit_max], [bracket_y, bracket_y], color=color, linewidth=2, solid_capstyle="butt")
        for x in (fit_min, fit_max):
            ax_linear.plot([1e3 * x, 1e3 * x], [bracket_y - 0.02, bracket_y], color=color, linewidth=2)

    full_response = gain(full_filter_min, full_filter_max)
    ax_linear.plot(mhz, full_response, color="black", linestyle="--", linewidth=1.2, label="Full-band filter")
    ax_db.plot(mhz, 20 * np.log10(np.maximum(full_response, 1e-12)), color="black", linestyle="--", linewidth=1.2)

    for ax in (ax_linear, ax_db):
        for index, edge in enumerate(band_edges):
            ax.axvline(1e3 * edge, color="#52514e", linewidth=0.8, alpha=0.6, label="Core boundaries" if (ax is ax_linear and index == 0) else None)
        ax.grid(False)

    ax_linear.axhline(core_gain, color="#52514e", linestyle=":", linewidth=1.0, label=f"Target gain at core edges ({core_gain:g})")
    ax_linear.text(1e3 * x_min, 1.175, "  fit bands", color="#52514e", va="bottom", fontsize=9)
    ax_linear.set_ylim(0, 1.22)
    ax_linear.set_ylabel("Amplitude gain |H|^2 (zero-phase)")
    ax_linear.set_title(f"Subband filter responses (Butterworth order {filter_order}, applied forward and backward)")

    ax_db.axhline(20 * np.log10(fit_edge_gain), color="#52514e", linestyle=":", linewidth=1.0)
    ax_db.set_ylim(-100, 5)
    ax_db.set_xlim(1e3 * x_min, 1e3 * x_max)
    ax_db.set_xlabel("Frequency (mHz)")
    ax_db.set_ylabel("Amplitude gain (dB)")

    handles, labels = ax_linear.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)

def initial_plot(path, t, d, f_min, f_max, core_edges=None, filter_edges=None):
    plot_time_series("Time Series", path / "time_series.png", t, d)
    plot_fourier_space("Fourier Space", path / "fourier_space.png", t, d, f_min, f_max, core_edges=core_edges, filter_edges=filter_edges)
    
    return

# Utilities -------------------------------------------------------------------------------

def unpack_signals(signals, sort=True):
    signals = jnp.asarray(signals)

    if signals.ndim == 1:
        if signals.shape[0] != 2:
            raise ValueError(
                f"A single signal must have shape (2,), got {signals.shape}"
            )
        signals = signals[None, :]

    if sort is True:
        signals = signals[jnp.argsort(signals[:, 0])]

    fs = signals[:, 0]
    Qs = signals[:, 1]

    return fs, Qs

def get_fft(t, d, f_min, f_max):
    dt = np.mean(np.diff(t))
    f = np.fft.rfftfreq(len(d), dt)
    p = dt * np.abs(np.fft.rfft(d))
    mask = (f >= f_min) & (f <= f_max)

    return f[mask], p[mask]

def get_decay_sine_fourier(f, frequency, decay_rate, amplitude, phase):
    positive_term = jnp.exp(1j * phase) / (decay_rate + 1j * 2 * jnp.pi * (f - frequency))
    negative_term = jnp.exp(-1j * phase) / (decay_rate + 1j * 2 * jnp.pi * (f + frequency))

    return amplitude * (positive_term - negative_term) / (2j)

def get_model_fourier(f, fs, ks, amplitudes, phases):
    model_p = jnp.zeros_like(f, dtype=jnp.complex128)

    for frequency, decay_rate, amplitude, phase in zip(fs, ks, amplitudes, phases):
        model_p = model_p + get_decay_sine_fourier(f, frequency, decay_rate, amplitude, phase)

    return model_p

def get_bounds(signals, f_min, f_max, Q_min, Q_max, f_margin=1 / 8, log_Q_margin=1 / 8):
    fs, Qs = unpack_signals(signals)

    log_Q_space_min = jnp.log(Q_min)
    log_Q_space_max = jnp.log(Q_max)

    frequency_min = jnp.maximum(fs - f_margin, f_min)
    frequency_max = jnp.minimum(fs + f_margin, f_max)

    log_Qs = jnp.log(Qs)
    log_Q_min = jnp.maximum(log_Qs - log_Q_margin, log_Q_space_min)
    log_Q_max = jnp.minimum(log_Qs + log_Q_margin, log_Q_space_max)

    quality_factor_min = jnp.exp(log_Q_min)
    quality_factor_max = jnp.exp(log_Q_max)

    return jnp.stack((frequency_min, frequency_max, quality_factor_min, quality_factor_max), axis=-1)

def get_shift(x, y):
    a, b, c = np.polyfit(x, y, 2)
    x_shift = -b / (2 * a)

    return x_shift

def get_band_edges(path, t, d, f_min, f_max, Q_min, Q_max, f_points, Q_points, subbands, transients=None):
    bandwidth = (f_max - f_min) / subbands
    edges = np.empty(subbands + 1)
    edges_init = np.empty(subbands + 1)
    edges[0] = f_min
    edges[-1] = f_max
    edges_init[0] = f_min
    edges_init[-1] = f_max

    for i in range(subbands - 1):
        f_edge_init = f_min + (i + 1) * bandwidth
        half_width = bandwidth / 4

        f_space, Q_space, log_prob_space = grid_search(t, d, f_edge_init - half_width, f_edge_init + half_width, Q_min, Q_max, f_points, Q_points, B=f_max - f_min, transients=transients)

        shifted = log_prob_space - np.min(log_prob_space)
        max_shifted = np.max(shifted)
        normalized = shifted / max_shifted if max_shifted > 0 else np.zeros_like(shifted)

        penalty = ((f_space - f_edge_init) / half_width) ** 2
        weighted = normalized # + penalty[:, None]

        frequency_scores = np.min(weighted, axis=1)
        best_f_idx = np.argmin(frequency_scores)
        edges[i + 1] = f_space[best_f_idx]
        edges_init[i + 1] = f_edge_init

    return edges_init, edges

REPOSITORY_NAME = "seismology-repository"
DATA_SUFFIXES = ("", ".dat", ".ascii", ".txt")   # accepted extensions, in order of preference

def get_repository_root():
    """The data root: the nearest directory named seismology-repository above this script (it also
    finds the repository from a snapshot copy under seismology-repository/snapshots/), else the
    BATS_DATA_ROOT environment variable, else the working directory."""
    for directory in Path(__file__).resolve().parents:
        if directory.name == REPOSITORY_NAME:
            return directory
    return Path(os.environ.get("BATS_DATA_ROOT", Path.cwd()))

def load_data(type, event, network, station, channel=None, root=None):
    """Two-column (time, value) text file <root>/<type>/<event>/<network>_<station>[_<channel>][ext].

    Observed and synthetic files share one naming convention; the extension may be none, .dat,
    .ascii or .txt. An older observed file named <network>_<station>_TS.ascii is still accepted.
    """
    if type not in ("observed", "synthetic", "prem"):
        raise ValueError(f"Unknown data type {type!r}; expected 'observed', 'synthetic' or 'prem'.")
    directory = Path(root) if root is not None else get_repository_root()
    directory = directory / type / event
    stem = f"{network}_{station}" if channel is None else f"{network}_{station}_{channel}"
    candidates = [directory / f"{stem}{suffix}" for suffix in DATA_SUFFIXES] + [directory / f"{stem}_TS.ascii"]
    found = [candidate for candidate in candidates if candidate.is_file()]
    if not found:
        raise FileNotFoundError(f"No data file for {stem} in {directory} (looked for: {', '.join(c.name for c in candidates)}).")
    if len(found) > 1:
        print(f"Several data files for {stem}: {', '.join(f.name for f in found)}; using {found[0].name}.", flush=True)
    print(f"Loading {found[0]}", flush=True)
    data = np.loadtxt(found[0])
    return data[:, 0], data[:, 1]

def get_filter_time_constant(fs, f_min, f_max, order=DEFAULT_FILTER_ORDER):
    """Decay time (s) of the filter's slowest pole, tau = -1 / (fs ln|p|): how long ringing lasts.

    For a narrow Butterworth bandpass the slowest poles sit near the band edges, so tau is set by
    the bandwidth (roughly 1 / (2 pi (B / 2) sin(pi / (2 order)))); for a wide band it is set by
    the lower edge frequency instead. Measured from the actual poles, so both cases are covered.
    """
    _, poles, _ = butter(order, [f_min, f_max], btype="bandpass", fs=fs, output="zpk")
    decay_rates = -np.log(np.abs(poles)) * fs
    return 1.0 / np.min(decay_rates)

def get_statistical_bandwidth(filter_min, filter_max, filter_rate, order=DEFAULT_FILTER_ORDER):
    """Statistical bandwidth B_eff (Hz) of the zero-phase bandpass (filter_data), for N = 2 T B_eff.

    White noise through sosfiltfilt has power spectrum proportional to S(f) = |H(f)|^4 (forward and
    backward pass). The sum of squares of that filtered noise over a record of length T has the mean and
    variance of a chi-square with 2 T B_eff degrees of freedom (Satterthwaite moment matching), where
        B_eff = (integral S df)^2 / integral S^2 df   over [0, Nyquist].
    It replaces the filter's -6 dB width filter_max - filter_min, which needs a choice of edges; for the
    order-8 Butterworth used here the two agree to about 0.5%. Assumes the noise entering the filter is
    white across the band (the locally-white approximation) and T much longer than the filter's memory.
    Integrated by the trapezoid rule on a grid resolving the band (>= 400 points per filter width).
    """
    nyquist = 0.5 * filter_rate
    width = filter_max - filter_min
    sos = butter(order, [filter_min, filter_max], btype="bandpass", fs=filter_rate, output="sos")
    frequencies = np.linspace(0.0, nyquist, max(200_001, int(400 * nyquist / width) + 1))
    _, response = sosfreqz(sos, worN=frequencies, fs=filter_rate)
    power = np.abs(response) ** 4
    integrate = getattr(np, "trapezoid", None) or np.trapz              # np.trapz before NumPy 2.0
    return float(integrate(power, frequencies) ** 2 / integrate(power ** 2, frequencies))

def get_fit_band(filter_min, filter_max, fs, order=DEFAULT_FILTER_ORDER, fit_edge_gain=DEFAULT_FIT_EDGE_GAIN):
    """Fit band around a filter band: each side extends outward from the filter edge until the
    zero-phase (forward-backward) amplitude gain |H(f)|^2 falls to fit_edge_gain, solved per side by
    root-finding (the skirt is monotonic outside the passband). A mode beyond the fit band therefore
    leaks in at no more than fit_edge_gain of its amplitude, and modes inside it are fitted where they
    are. The upper side reaches further, since the skirt falls more slowly above the band in linear
    frequency. The lower edge stops at half the filter's lower edge and the upper edge at 0.45 fs;
    at a limit the gain there is above the target. fit_edge_gain >= 1/2 gives the filter band itself.
    Returns (fit_min, fit_max).
    """
    if fit_edge_gain >= 0.5:
        return filter_min, filter_max
    sos = butter(order, [filter_min, filter_max], btype="bandpass", fs=fs, output="sos")

    def excess(f):
        _, response = sosfreqz(sos, worN=[f], fs=fs)
        return float(np.abs(response[0]) ** 2) - fit_edge_gain

    lower_limit, upper_limit = 0.5 * filter_min, 0.45 * fs
    fit_min = lower_limit if excess(lower_limit) > 0 else brentq(excess, lower_limit, filter_min, xtol=1e-12)
    fit_max = upper_limit if excess(upper_limit) > 0 else brentq(excess, filter_max, upper_limit, xtol=1e-12)
    return fit_min, fit_max

def get_filter_gain(fs, Qs, filter_min, filter_max, sampling_rate, order=DEFAULT_FILTER_ORDER):
    """Complex gain of filter_data's zero-phase bandpass on A exp(-pi f t / Q) sin(2 pi f t + phi).

    The signal is Im[A e^(i phi) e^(s t)] with s = -pi f / Q + 2 pi i f. sosfiltfilt runs H forward
    (input e^(s t)) and then backward (input e^(-s t) in reversed time), so in steady state the output
    is Im[G A e^(i phi) e^(s t)] with G = H(e^(s dt)) H(e^(-s dt)): amplitude times |G|, phase plus arg G.
    For an undamped signal G = |H(f)|^2 and arg G = 0. This is the exact gain of the mode's own term: the
    filter's transients are separate terms of the model (get_filter_transients), so the fitted amplitude
    and phase are A |G| and phi + arg G for any Q.
    """
    fs = np.asarray(fs, dtype=float)
    Qs = np.asarray(Qs, dtype=float)
    sos = butter(order, [filter_min, filter_max], btype="bandpass", fs=sampling_rate, output="sos")
    z = np.exp((-np.pi * fs / Qs + 2j * np.pi * fs) / sampling_rate)

    def response(z):
        z_inverse = 1.0 / z
        out = np.ones_like(z, dtype=complex)
        for b0, b1, b2, a0, a1, a2 in sos:
            out = out * (b0 + b1 * z_inverse + b2 * z_inverse ** 2) / (a0 + a1 * z_inverse + a2 * z_inverse ** 2)
        return out

    return response(z) * response(1.0 / z)

def get_filter_band(core_min, core_max, fs, order=DEFAULT_FILTER_ORDER, core_gain=DEFAULT_CORE_GAIN):
    """Filter passband that keeps at least core_gain of a signal's amplitude at both core edges.

    The zero-phase (forward-backward) filter's amplitude gain is |H(f)|^2, which is 1/2 (-6 dB) at
    its own edges. Each side of the passband is widened by the smallest amount that brings the gain
    at its core edge up to core_gain, solved per side by root-finding and iterated because the two
    sides interact slightly. The lower edge never goes below half the core's lower edge, and the
    upper edge stays below 0.45 fs; if a limit stops a side short, the achieved gain is returned.
    For order 8 and core_gain 0.99, each side moves out by roughly 0.2 core widths.
    Returns (filter_min, filter_max, gain achieved at the weaker core edge).
    """
    width = core_max - core_min
    lower_limit = 0.5 * core_min
    upper_limit = 0.45 * fs

    def edge_gains(low, high):
        sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
        _, response = sosfreqz(sos, worN=[core_min, core_max], fs=fs)
        return np.abs(response) ** 2

    def smallest_widening(deficit, k_limit):
        """Smallest k in [0, k_limit] with deficit(k) >= 0, or k_limit if none."""
        if deficit(0.0) >= 0:
            return 0.0
        k_high = min(0.25, k_limit)
        while deficit(k_high) < 0 and k_high < k_limit:
            k_high = min(2 * k_high, k_limit)
        if deficit(k_high) < 0:
            return k_limit
        return brentq(deficit, 0.0, k_high, xtol=1e-7)

    k_lower_limit = (core_min - lower_limit) / width
    k_upper_limit = (upper_limit - core_max) / width
    low, high = core_min, core_max

    for _ in range(20):
        k_upper = smallest_widening(lambda k: edge_gains(low, core_max + k * width)[1] - core_gain, k_upper_limit)
        new_high = core_max + k_upper * width
        k_lower = smallest_widening(lambda k: edge_gains(core_min - k * width, new_high)[0] - core_gain, k_lower_limit)
        new_low = core_min - k_lower * width
        converged = abs(new_low - low) < 1e-9 * width and abs(new_high - high) < 1e-9 * width
        low, high = new_low, new_high
        if converged:
            break

    achieved = float(np.min(edge_gains(low, high)))
    if achieved < core_gain - 1e-6:
        print(f"Warning: filter for {1000 * core_min:.3f}-{1000 * core_max:.3f} mHz keeps only {achieved:.3f} of the amplitude at the core edges.", flush=True)

    return low, high, achieved

def get_decimation(sampling_rate, filter_min, filter_max, fit_max, order=DEFAULT_FILTER_ORDER, alias_gain=ALIAS_GAIN):
    """Integer decimation factor for data already filtered to [filter_min, filter_max].

    Content at f above the new Nyquist f_N aliases to 2 f_N - f. Requiring every frequency that lands
    at or below fit_max to have gain <= alias_gain gives 2 f_N - fit_max >= f_alias, where f_alias is
    the frequency above the band at which the zero-phase gain |H(f)|^2 falls to alias_gain:
        f_N = (fit_max + f_alias) / 2  (>= fit_max),   k = floor(sampling_rate / (2 f_N)) >= 1.
    Returns (k, f_alias, new Nyquist).
    """
    _, f_alias = get_fit_band(filter_min, filter_max, sampling_rate, order, alias_gain)
    nyquist = 0.5 * (fit_max + max(f_alias, fit_max))
    k = max(1, int(np.floor(sampling_rate / (2.0 * nyquist))))
    return k, f_alias, 0.5 * sampling_rate / k

def filter_data(t, d, f_min, f_max, order=DEFAULT_FILTER_ORDER, trim_seconds=DEFAULT_TRIM_SECONDS, return_info=False):
    """Zero-phase bandpass of the whole record, then drop its first trim_seconds (front only).

    The trim is physical (the rupture, clipped early samples, large early aftershocks), not a filter
    setting: the filter's start-up and end transients are fitted exactly (get_filter_transients), so no
    ringing is waited out and the end of the record is kept. Filtering runs before the trim, so the
    trimmed samples only enter through the filter's state at the new start, which the transients absorb.
    Returns (t, d) with t = 0 at the first kept sample; with return_info, also a dict with the trim (s),
    the kept record's start on the raw clock (s) and the filter's slowest decay time (s).
    """
    if trim_seconds < 0:
        raise ValueError(f"trim_seconds must be >= 0, not {trim_seconds}.")
    fs = 1 / np.mean(np.diff(t))
    sos = butter(order, [f_min, f_max], btype="bandpass", fs=fs, output="sos")
    filtered_d = sosfiltfilt(sos, d)

    trim = int(np.ceil(trim_seconds * fs - 1e-9))
    if trim >= len(t) - 2:
        raise ValueError(f"trim_seconds = {trim_seconds:g} s leaves no record (the record is {(t[-1] - t[0]) / 3600:.1f} h long).")

    t_trimmed = t[trim:]
    result = (t_trimmed - t_trimmed[0], filtered_d[trim:])

    if return_info:
        info = {
            "trim_seconds": float(t[trim] - t[0]),
            "start_seconds": float(t[trim] - t[0]),   # kept record's t = 0 on the raw clock
            "time_constant": get_filter_time_constant(fs, f_min, f_max, order),
        }
        return result + (info,)

    return result

# Run -------------------------------------------------------------------------------------

def colony(t, d, f_min, f_max, Q_min, Q_max, f_points, Q_points, f_margin, log_Q_margin, depth, warmup, sample, devices, cores, diagnostics, signal_step, path, min_novelty=0.0, prune=False, core=None, trim_seconds=DEFAULT_TRIM_SECONDS, filter_band=None, filter_order=DEFAULT_FILTER_ORDER, max_condition=DEFAULT_MAX_CONDITION, sample_seconds=None, downsample=True, selection=DEFAULT_SELECTION):
    """Fit one subband, using three nested frequency ranges.

    core = (core_min, core_max, closed_above): the true subband; only signals whose frequency lies
        in it are returned. None = keep everything in the fit band.
    filter_band = (filter_min, filter_max, core_edge_gain): the band the data are filtered to, wide
        enough that the zero-phase filter keeps >= core_gain of a signal's amplitude at the core
        edges. Its statistical bandwidth sets B (N = 2 T B_eff - K), because it is the band the noise
        passes through. None = the core.
    [f_min, f_max]: the fit band, the filter band plus padding. Signals are searched and fitted
        here: a damped sinusoid passes the filter with only its amplitude changed, so modes leaking
        in from beyond the filter edges are fitted at their true f and Q.
    The filter's start-up and end transients are fitted alongside every model (get_filter_transients),
    so the model of the filtered record is exact and only the physical front trim (trim_seconds) is dropped.
    """
    core_min, core_max, closed_above = core if core is not None else (f_min, f_max, True)
    filter_min, filter_max, core_edge_gain = filter_band if filter_band is not None else (core_min, core_max, 0.5)

    t, d, filter_info = filter_data(t, d, filter_min, filter_max, order=filter_order, trim_seconds=trim_seconds, return_info=True)
    filter_rate = float(1 / np.mean(np.diff(t)))       # rate the filter ran at (its gain is defined there)

    # Downsample the filtered, trimmed record (see get_decimation). t keeps its origin (t = 0 at the
    # end of the trim), so amplitudes, phases and start_hours are unchanged; N = 2BT does not depend
    # on the sample count, and get_log_prob and the Fisher covariance rescale by n consistently.
    decimation, f_alias, nyquist = get_decimation(filter_rate, filter_min, filter_max, f_max, filter_order) if downsample else (1, float("nan"), 0.5 * filter_rate)
    if decimation > 1:
        t, d = t[::decimation], d[::decimation]
    # The filter's transients on this colony's sample grid, fitted with every model.
    transients = get_filter_transients(t, filter_min, filter_max, filter_rate, filter_order)
    core_edges = (core_min, core_max)
    filter_edges = (filter_min, filter_max)

    B = get_statistical_bandwidth(filter_min, filter_max, filter_rate, filter_order)   # B_eff: sets N = 2 T B_eff - K
    colony_summary = {
        "core_min": core_min, "core_max": core_max, "filter_min": filter_min, "filter_max": filter_max,
        "fit_min": f_min, "fit_max": f_max, "core_edge_gain": core_edge_gain, "trim_hours": filter_info["trim_seconds"] / 3600,
        "start_hours": filter_info["start_seconds"] / 3600, "sampling_rate": filter_rate, "filter_order": filter_order,
        "decimation": decimation, "bandwidth": B, "effective_samples": get_effective_samples(t, B, transients),
    }

    initial_plot(path, t, d, f_min, f_max, core_edges, filter_edges)

    residual = d

    thumbprints = []
    checkpoints = [None] * depth
    signals = jnp.empty((0, 2))
    bounds = jnp.empty((0, 4))

    log_prob, glob_ll, noise_variance, snr, k2, *_, bic, score = get_statistics(t, d, B, signals, f_min, f_max, Q_min, Q_max, max_condition=max_condition, transients=transients, selection=selection)
    save_iteration_diagnostics(path / "diagnostic" / "tables", signals, noise_variance, snr, log_prob, glob_ll, bic, k2)

    # The s = 0 score is the first measured point: the selection score is assumed unimodal in the
    # signal count, so the greedy search stops as soon as a refined score falls below the previous one.
    zero_glob_ll = float(glob_ll)
    zero_bic = float(bic)
    score_name = SCORE_NAMES[selection]
    thumbprints.append((0, float(score)))

    start_time = perf_counter()
    tag = f"[{1000 * core_min:.3f}-{1000 * core_max:.3f} mHz]"

    print(
        f"{tag} Starting... (selection by {score_name}; BIC at 0 signals: {float(bic):.2f}; Bretthorst {float(glob_ll):.2f}; max condition number {max_condition:g})\n"
        f"{tag} Bands: core {1000 * core_min:.3f}-{1000 * core_max:.3f} mHz; filter {1000 * filter_min:.3f}-{1000 * filter_max:.3f} mHz "
        f"(order {filter_order}, {core_edge_gain:.3f} of amplitude kept at the core edges); fit {1000 * f_min:.3f}-{1000 * f_max:.3f} mHz\n"
        f"{tag} Front trim {filter_info['trim_seconds'] / 3600:.2f} h (physical; none for the filter); {t[-1] / 3600:.1f} h of record used. "
        f"Filter transients: {get_transient_count(transients)} functions fitted with every model (slowest filter decay {filter_info['time_constant'] / 3600:.2f} h), "
        f"B_eff {1e6 * B:.1f} uHz (filter -6 dB width {1e6 * (filter_max - filter_min):.1f} uHz); N = 2 T B_eff - K = {get_effective_samples(t, B, transients)}\n"
        f"{tag} Downsampled by {decimation} to {1000 * 0.5 * filter_rate / decimation:.3f} mHz Nyquist "
        f"({len(t)} samples; gain falls to {ALIAS_GAIN:g} at {1000 * f_alias:.3f} mHz, so aliases onto the fit band are below that)\n",
        flush=True,
    )

    for iteration in range(depth):
        iteration_start = perf_counter()

        if len(signals) > 0:
            model = get_model(t, d, signals, transients)
            residual = d - model

        grid_start = perf_counter()
        signal = grid_search_orchestrator(path, signals, t, residual, f_min, f_max, Q_min, Q_max, f_points, Q_points, cores, min_novelty, B, transients)
        grid_elapsed = perf_counter() - grid_start

        if signal is None:
            print(f"{tag} No resolvable candidate (novelty >= {min_novelty}) left; stopping greedy search at {len(signals)} signals.\n", flush=True)
            break

        signal_bounds = get_bounds(signal, f_min, f_max, Q_min, Q_max, f_margin, log_Q_margin)

        signal = jnp.asarray(signal).reshape(1, 2)
        signal_bounds = jnp.asarray(signal_bounds).reshape(1, 4)

        signals = jnp.concatenate([signals, signal], axis=0)
        bounds = jnp.concatenate([bounds, signal_bounds], axis=0)

        refined = len(signals) % signal_step == 0

        nuts_start = perf_counter()
        if refined:
            signals, bounds = nuts(t, d, B, signals, bounds, warmup, sample, devices, tag=tag, sample_seconds=sample_seconds, transients=transients)
        nuts_elapsed = perf_counter() - nuts_start

        # Linear dependence: once the newest signal is (numerically) a combination of the others, all
        # resolvable signals are taken to be fitted. This count is an invalid model: it is kept as the last
        # checkpoint with score -inf (the right-hand anchor of the bisection, never selected) and is not
        # refitted, and the greedy search stops.
        condition = get_basis_condition(t, signals)
        if condition > max_condition:
            checkpoints[iteration] = (signals, bounds)
            thumbprints.append((len(signals), float("-inf")))
            print(
                f"{tag} Basis condition number {condition:.3g} exceeds {max_condition:g} at {len(signals)} signals "
                f"(signal {len(signals)} is not linearly independent of the others): scored -inf, not refitted; stopping greedy search.\n",
                flush=True,
            )
            break

        if diagnostics == "full":
            checkpoints[iteration] = (signals, bounds)

            log_prob, glob_ll, noise_variance, snr, k2, fs, Qs, fs_unc, Qs_unc, amplitudes, phases, covariance, vif, bic, score = get_statistics(t, d, B, signals, f_min, f_max, Q_min, Q_max, max_condition=max_condition, transients=transients, selection=selection)

            if refined:
                thumbprints.append((len(signals), float(score)))

            save_iteration_diagnostics(path / "diagnostic" / "tables", signals, noise_variance, snr, log_prob, glob_ll, bic, k2)
            save_signal_diagnostics(path / "diagnostic" / "tables", fs, Qs, fs_unc, Qs_unc, amplitudes, phases, vif)
            plot_time_series("Time Series", path / "diagnostic" / "time_series" /f"time_series_{len(signals)}.png", t, d, signals, transients=transients)
            plot_fourier_space(f"Fourier Space {len(signals)} Signal Model", path / "diagnostic" / "fourier_space" / f"fourier_space_{len(signals)}.png", t, d, f_min, f_max, signals, core_edges=core_edges, filter_edges=filter_edges, transients=transients)
            plot_signal_space(f"f-Q Diagram {len(signals)} Signal Model", path / "diagnostic" / "signal_space" / f"signal_space_{len(signals)}.png", fs, Qs, fs_unc, Qs_unc, core_edges=core_edges, f_range=(f_min, f_max), filter_edges=filter_edges)
            plot_covariance(f"Parameter Correlation {len(signals)} Signal Model", path / "diagnostic" / "covariance" / f"covariance_{len(signals)}.png", signals, covariance, edges=core_edges)
        else:
            checkpoints[iteration] = (signals, bounds)

            if refined:
                log_prob, glob_ll, noise_variance, snr, k2, fs, Qs, fs_unc, Qs_unc, amplitudes, phases, covariance, vif, bic, score = get_statistics(t, d, B, signals, f_min, f_max, Q_min, Q_max, max_condition=max_condition, transients=transients, selection=selection)
                thumbprints.append((len(signals), float(score)))

                save_iteration_diagnostics(path / "diagnostic" / "tables", signals, noise_variance, snr, log_prob, glob_ll, bic, k2)
                save_signal_diagnostics(path / "diagnostic" / "tables", fs, Qs, fs_unc, Qs_unc, amplitudes, phases, vif)
                plot_time_series("Time Series", path / "diagnostic" / "time_series" / f"time_series_{len(signals)}.png", t, d, signals, transients=transients)
                plot_fourier_space(f"Fourier Space {len(signals)} Signal Model", path / "diagnostic" / "fourier_space" / f"fourier_space_{len(signals)}.png", t, d, f_min, f_max, signals, core_edges=core_edges, filter_edges=filter_edges, transients=transients)
                plot_signal_space(f"f-Q Diagram {len(signals)} Signal Model", path / "diagnostic" / "signal_space" / f"signal_space_{len(signals)}.png", fs, Qs, fs_unc, Qs_unc, core_edges=core_edges, f_range=(f_min, f_max), filter_edges=filter_edges)
                plot_covariance(f"Parameter Correlation {len(signals)} Signal Model", path / "diagnostic" / "covariance" / f"covariance_{len(signals)}.png", signals, covariance, edges=core_edges)

        iteration_elapsed = perf_counter() - iteration_start
        total_elapsed = perf_counter() - start_time

        likelihood_line = f"{tag} {score_name} at {len(signals)} signals: {thumbprints[-1][1]:.2f} (BIC {float(bic):.2f}; Bretthorst {float(glob_ll):.2f})\n" if refined else ""

        print(
            f"{tag} Signal {len(signals)} completed in {iteration_elapsed:.2f} seconds (total elapsed: {total_elapsed:.2f} seconds)\n"
            f"{tag} Grid search time: {grid_elapsed:.2f} seconds; NUTS time: {nuts_elapsed:.2f} seconds\n"
            f"{likelihood_line}",
            flush=True,
        )

        # Early stop: only on a refined score lower than the previous refined score.
        if refined and thumbprints[-1][1] < thumbprints[-2][1]:
            (previous_count, previous_score), (current_count, current_score) = thumbprints[-2], thumbprints[-1]
            print(
                f"{tag} {score_name} decreased from {previous_score:.2f} ({previous_count} signals) "
                f"to {current_score:.2f} ({current_count} signals); stopping greedy search.\n",
                flush=True,
            )
            break

    final_start = perf_counter()
    checkpoints = [checkpoint for checkpoint in checkpoints if checkpoint is not None]

    if not checkpoints:
        print(f"{tag} Colony found no resolvable signals.\n", flush=True)
        noise_scale = get_posterior_variance(t, d, B, jnp.empty((0, 2)), transients)
        colony_summary.update(selected=0, kept=0, glob_ll=zero_glob_ll, bic=zero_bic, noise_scale=noise_scale)
        return jnp.empty((0, 2)), jnp.empty((0, 4)), noise_scale, empty_marginal(colony_summary)

    checkpoint_by_count = {int(checkpoint[0].shape[0]): checkpoint for checkpoint in checkpoints}
    last_count = max(checkpoint_by_count)
    checkpoint_by_count[0] = (jnp.empty((0, 2)), jnp.empty((0, 4)))

    # If the greedy search stopped early (or depth is not a multiple of signal_step), the last
    # checkpoint was never refined. Refine and score it so the bisection has a right-hand anchor
    # scored the same way as every other count (at the MAP). A count that exceeded the condition
    # limit is already scored (-inf) and is not refitted.
    if last_count not in {int(count) for count, _ in thumbprints}:
        last_signals, last_bounds = checkpoint_by_count[last_count][0], checkpoint_by_count[last_count][1]
        checkpoint_by_count[last_count] = nuts(t, d, B, last_signals, last_bounds, warmup, sample, devices, tag=tag, sample_seconds=sample_seconds, transients=transients)
        last_score = float(get_statistics(t, d, B, checkpoint_by_count[last_count][0], f_min, f_max, Q_min, Q_max, max_condition=max_condition, transients=transients, selection=selection)[-1])
        print(f"{tag} Refined the last checkpoint: {score_name} at {last_count} signals: {last_score:.2f}\n", flush=True)
        thumbprints.append((last_count, last_score))

    thumbprints = np.asarray(thumbprints, dtype=float)

    scores = {int(count): float(score) for count, score in thumbprints if np.isfinite(score) and int(count) in checkpoint_by_count}
    refined_checkpoints = {count: checkpoint_by_count[count] for count in scores}

    while True:
        best_count = max(scores, key=scores.get)
        measured_counts = sorted(scores)

        left_counts = [count for count in measured_counts if count < best_count]
        right_counts = [count for count in measured_counts if count > best_count]

        left_limit = left_counts[-1] if left_counts else 0
        right_limit = right_counts[0] if right_counts else last_count

        candidates = []

        if best_count - left_limit > 1:
            candidate = (left_limit + best_count) // 2
            if candidate not in scores and candidate in checkpoint_by_count:
                candidates.append(candidate)

        if right_limit - best_count > 1:
            candidate = (best_count + right_limit) // 2
            if candidate not in scores and candidate in checkpoint_by_count:
                candidates.append(candidate)

        candidates = sorted(set(candidates))
        if not candidates:
            break

        candidate_refits = nuts_orchestrator([checkpoint_by_count[count] for count in candidates], t, d, B, warmup, sample, devices, tag=tag, sample_seconds=sample_seconds, transients=transients)

        for count, checkpoint in zip(candidates, candidate_refits):
            refined_checkpoints[count] = checkpoint
            statistics = get_statistics(t, d, B, checkpoint[0], f_min, f_max, Q_min, Q_max, max_condition=max_condition, transients=transients, selection=selection)

            log_prob, glob_ll, noise_variance, snr, k2 = statistics[:5]
            bic, score = statistics[-2], statistics[-1]
            scores[count] = float(score)
            print(f"{tag} Bisection: {score_name} at {count} signals: {float(score):.2f} (BIC {float(bic):.2f}; Bretthorst {float(glob_ll):.2f})\n", flush=True)

            save_iteration_diagnostics(path / "result", checkpoint[0], noise_variance, snr, log_prob, glob_ll, bic, k2)

    best_count = max(scores, key=scores.get)
    signals, bounds = refined_checkpoints[best_count]
    print(f"{tag} Selected {best_count} signals ({score_name} {scores[best_count]:.2f})\n", flush=True)

    if best_count == 0:
        print(f"{tag} Colony completed in {perf_counter() - start_time:.2f} seconds with 0 signals\n", flush=True)
        noise_scale = get_posterior_variance(t, d, B, signals, transients)
        colony_summary.update(selected=0, kept=0, glob_ll=zero_glob_ll, bic=zero_bic, noise_scale=noise_scale)
        return signals, bounds, noise_scale, empty_marginal(colony_summary)

    if prune:
        signals, bounds, removed = prune_signals(t, d, B, signals, bounds, f_min, f_max, Q_min, Q_max, max_condition, transients, selection)
        removed_lines = "".join(f"\n{tag}   removed f={f_removed:.6e} Hz, Q={Q_removed:.2f}" for f_removed, Q_removed in removed)
        print(f"{tag} Pruning removed {len(removed)} signal(s); {len(signals)} remain.{removed_lines}\n", flush=True)

    log_prob, glob_ll, noise_variance, snr, k2, fs, Qs, fs_unc, Qs_unc, amplitudes, phases, covariance, vif, bic, score = get_statistics(t, d, B, signals, f_min, f_max, Q_min, Q_max, max_condition=max_condition, transients=transients, selection=selection)
    model = get_model(t, d, signals, transients)

    save_signal_diagnostics(path / "result", fs, Qs, fs_unc, Qs_unc, amplitudes, phases, vif)
    plot_time_series("Time Series", path / "result" / f"time_series_{len(signals)}.png", t, d, signals, model=model)
    plot_fourier_space(f"Fourier Space {len(signals)} Signal Model", path / "result" / f"fourier_space_{len(signals)}.png", t, d, f_min, f_max, signals, core_edges=core_edges, filter_edges=filter_edges, transients=transients)
    plot_fourier_space(f"Fourier Space {len(signals)} Signal Model", path / "result" / f"fourier_space_{len(signals)}_model.png", t, model, f_min, f_max, core_edges=core_edges, filter_edges=filter_edges)
    plot_signal_space(f"f-Q Diagram {len(signals)} Signal Model", path / "result" / f"signal_space_{len(signals)}.png", fs, Qs, fs_unc, Qs_unc, core_edges=core_edges, f_range=(f_min, f_max), filter_edges=filter_edges)
    plot_covariance(f"Parameter Correlation {len(signals)} Signal Model", path / "result" / f"covariance_{len(signals)}.png", signals, covariance, edges=core_edges)

    final_elapsed = perf_counter() - final_start
    posterior_variance = get_posterior_variance(t, d, B, signals, transients)

    # Ownership: keep only signals whose frequency lies in this colony's core band.
    fs_all = np.asarray(signals)[:, 0]
    owned = (fs_all >= core_min) & ((fs_all <= core_max) if closed_above else (fs_all < core_max))
    core_signals = jnp.asarray(np.asarray(signals)[owned])
    core_bounds = jnp.asarray(np.asarray(bounds)[owned])

    print(
        f"{tag} Final stage completed in {final_elapsed:.2f} seconds\n"
        f"{tag} Colony completed in {perf_counter() - start_time:.2f} seconds: kept {int(owned.sum())} of {len(signals)} signal(s) in the core band\n",
        flush=True,
    )

    # Marginal record: this colony's own statistics (its data, filter, sigma and NUTS run) for the
    # signals it keeps. get_statistics returns them f-sorted, so ownership is re-applied to that order.
    fs_sorted = np.asarray(fs)
    owned_sorted = (fs_sorted >= core_min) & ((fs_sorted <= core_max) if closed_above else (fs_sorted < core_max))
    colony_summary.update(
        selected=best_count, kept=int(owned.sum()), glob_ll=float(glob_ll), bic=float(bic), noise_scale=posterior_variance,
    )
    marginal = make_marginal(colony_summary, owned_sorted, fs, Qs, fs_unc, Qs_unc, amplitudes, phases, vif, covariance)
    # Signals this colony fitted outside its core (padding). Not reported; the marginal fit uses those
    # past the global band edges as nuisance terms (see run).
    marginal["padding_fs"] = np.asarray(fs, dtype=float)[~np.asarray(owned_sorted)]
    marginal["padding_Qs"] = np.asarray(Qs, dtype=float)[~np.asarray(owned_sorted)]

    return core_signals, core_bounds, posterior_variance, marginal

def run(type, event, network, station, f_min, f_max, Q_min, Q_max, f_points, Q_points, f_margin, log_Q_margin, depth, warmup, sample, devices, cores, diagnostics, signal_step, subbands, path, min_novelty=0.0, prune=False, fit_edge_gain=DEFAULT_FIT_EDGE_GAIN, trim_seconds=DEFAULT_TRIM_SECONDS, filter_order=DEFAULT_FILTER_ORDER, core_gain=DEFAULT_CORE_GAIN, max_condition=DEFAULT_MAX_CONDITION, sample_seconds=None, downsample=True, selection=DEFAULT_SELECTION, channel=None, data_root=None):
    start_time = perf_counter()
    t_raw, d_raw = load_data(type, event, network, station, channel, root=data_root)
    # The full band is filtered like a colony: widened so the band edges keep >= core_gain of the amplitude.
    sampling_rate = 1 / np.mean(np.diff(t_raw))
    full_filter_min, full_filter_max, full_edge_gain = get_filter_band(f_min, f_max, sampling_rate, filter_order, core_gain)
    t, d, full_filter_info = filter_data(t_raw, d_raw, full_filter_min, full_filter_max, order=filter_order, trim_seconds=trim_seconds, return_info=True)
    full_start_hours = full_filter_info["start_seconds"] / 3600
    B = get_statistical_bandwidth(full_filter_min, full_filter_max, sampling_rate, filter_order)   # B_eff of the full-band filter
    transients = get_filter_transients(t, full_filter_min, full_filter_max, sampling_rate, filter_order)   # full-band filter
    print(
        f"Full band {1000 * f_min:.3f}-{1000 * f_max:.3f} mHz; filter {1000 * full_filter_min:.3f}-{1000 * full_filter_max:.3f} mHz "
        f"(order {filter_order}, {full_edge_gain:.3f} of amplitude kept at the band edges); front trim {full_filter_info['trim_seconds'] / 3600:.2f} h\n",
        flush=True,
    )

    edges_init, band_edges = get_band_edges(path, t, d, f_min, f_max, Q_min, Q_max, 100, 100, subbands, transients)
    plot_fourier_space("Fourier Space", path / "fourier_space.png", t, d, f_min, f_max, edges_init=edges_init, band_edges=band_edges)
    plot_filter_responses(path / "filter_response.png", band_edges, f_min, f_max, sampling_rate, filter_order, core_gain, fit_edge_gain)
    plot_time_series("Time Series", path / "time_series.png", t, d)

    numpyro.set_host_device_count(devices)

    signals, bounds, subband_variances, marginals = colony_orchestrator(path, t_raw, d_raw, band_edges, Q_min, Q_max, f_points, Q_points, f_margin, log_Q_margin, depth, warmup, sample, devices, cores, diagnostics, signal_step, min_novelty, prune, fit_edge_gain, trim_seconds, filter_order, core_gain, max_condition, sample_seconds, downsample, selection)

    signals = jnp.asarray(signals).reshape(-1, 2)

    # Colony boxes may reach into the padding past the global band; every kept signal lies in
    # a core band, so clipping the boxes to [f_min, f_max] keeps each signal inside its box.
    bounds = np.array(bounds, dtype=float).reshape(-1, 4)   # writable copy; np.asarray of a JAX array is read-only
    bounds[:, 0] = np.maximum(bounds[:, 0], f_min)
    bounds[:, 1] = np.minimum(bounds[:, 1], f_max)
    bounds = jnp.asarray(bounds)

    # Marginal result: each colony's own results for the signals it keeps, appended in subband order.
    # Nothing is refitted: every value comes from the colony that owns the signal (its filtered data,
    # sigma and NUTS run). Amplitudes and phases are moved from each colony's own clock to one common
    # reference time, the end of the longest trim. The covariance is block-diagonal: correlations
    # between subbands are not estimated.
    reference_hours = shift_marginals_to_reference(marginals)
    print(f"Marginal amplitudes and phases are at t = {reference_hours:.3f} h after the record start (the front trim).\n", flush=True)
    marginal = append_marginals(marginals)
    marginal_signals = jnp.stack((jnp.asarray(marginal["fs"]), jnp.asarray(marginal["Qs"])), axis=-1).reshape(-1, 2)
    # Marginal amplitudes and phases: the appended (f, Q) from all colonies are held fixed and the
    # amplitudes and phases are refitted jointly, by one linear solve, on the record seen through the
    # colonies' own filters, summed (get_filter_bank), from the common front trim on. Its model is exact,
    # as in every colony: the colonies' signals, plus the outer colonies' padding signals past f_min and
    # f_max, plus every colony filter's start-up and end transients. Nothing is masked or windowed, and
    # the bank passes nothing beyond the outer colonies' fit bands that their padding signals do not
    # cover. The fitted amplitudes and phases include the bank's gain: divided by its complex gain
    # (the sum of the colonies' gains) they describe the unfiltered signals at the reference time (the
    # CSV values). The colonies' own (filter-corrected, shifted) amplitudes and phases are kept
    # alongside for comparison. f, Q, their uncertainties and the covariance stay the colonies' own
    # (block-diagonal; correlations between subbands are not estimated).
    colony_amplitudes, colony_phases = marginal["amplitudes"].copy(), marginal["phases"].copy()
    t_marginal, d_marginal, bank_bands, bank_transients = get_filter_bank(t_raw, d_raw, band_edges, sampling_rate, filter_order, core_gain, fit_edge_gain, trim_seconds, downsample)
    # Nuisance terms: the outer colonies' padding signals past f_min or f_max. Their lines' tails reach
    # inside the band; fitted alongside, not reported.
    padding_fs = np.concatenate([np.asarray(colony_marginal.get("padding_fs", []), dtype=float) for colony_marginal in marginals])
    padding_Qs = np.concatenate([np.asarray(colony_marginal.get("padding_Qs", []), dtype=float) for colony_marginal in marginals])
    outside = (padding_fs < f_min) | (padding_fs > f_max)
    n_marginal = len(marginal["fs"])
    model, fitted_amplitudes, fitted_phases = get_linear_fit(
        t_marginal, d_marginal, np.concatenate((marginal["fs"], padding_fs[outside])), np.concatenate((marginal["Qs"], padding_Qs[outside])),
        extra_basis=bank_transients.T)
    fitted_amplitudes, fitted_phases = fitted_amplitudes[:n_marginal], fitted_phases[:n_marginal]
    full_gain = get_filter_bank_gain(marginal["fs"], marginal["Qs"], bank_bands, sampling_rate, filter_order)
    marginal["amplitudes"] = fitted_amplitudes / np.abs(full_gain)
    marginal["phases"] = np.angle(np.exp(1j * (fitted_phases - np.angle(full_gain))))
    residual_fraction = float(np.sqrt(np.mean((d_marginal - model) ** 2) / np.mean(d_marginal ** 2)))
    print(f"Marginal amplitudes and phases refitted jointly on the record through the colonies' summed filters, from {reference_hours:.2f} h "
          f"({len(t_marginal)} samples; no masking or windowing; "
          f"{int(outside.sum())} padding signals past the band edges and {bank_transients.shape[1]} filter-transient functions ({len(bank_bands)} filters) fitted as nuisance terms); "
          f"residual rms {100 * residual_fraction:.2f}% of the data rms.\n", flush=True)

    save_signal_diagnostics(path / "marginal_result", marginal["fs"], marginal["Qs"], marginal["fs_unc"], marginal["Qs_unc"], marginal["amplitudes"], marginal["phases"], marginal["vif"], extra_columns={"Subband": marginal["subband"], "Reference Time (h)": np.full(len(marginal["fs"]), reference_hours), "Filter Gain": np.abs(full_gain), "Colony Amplitude": colony_amplitudes, "Colony Phase (rad)": colony_phases})
    save_subband_summary(path / "marginal_result", [colony_marginal["summary"] for colony_marginal in marginals])
    plot_time_series("Time Series", path / "marginal_result" / f"time_series_{len(marginal_signals)}.png", t_marginal, d_marginal, marginal_signals, model=model)
    plot_fourier_space(f"Fourier Space {len(marginal_signals)} Signal Model", path / "marginal_result" / f"fourier_space_{len(marginal_signals)}.png", t_marginal, d_marginal, f_min, f_max, marginal_signals, core_edges=band_edges, edges_label="Subband boundaries", model=model, amplitudes=fitted_amplitudes, phases=fitted_phases)
    plot_fourier_space(f"Fourier Space {len(marginal_signals)} Signal Model", path / "marginal_result" / f"fourier_space_{len(marginal_signals)}_model.png", t_marginal, model, f_min, f_max, core_edges=band_edges, edges_label="Subband boundaries")
    plot_signal_space(f"f-Q Diagram {len(marginal_signals)} Signal Model", path / "marginal_result" / f"signal_space_{len(marginal_signals)}.png", marginal["fs"], marginal["Qs"], marginal["fs_unc"], marginal["Qs_unc"], core_edges=band_edges, f_range=(f_min, f_max), edges_label="Subband boundaries")
    plot_covariance(f"Parameter Correlation {len(marginal_signals)} Signal Model", path / "marginal_result" / f"covariance_{len(marginal_signals)}.png", marginal_signals, marginal["covariance"], groups=marginal["subband"], edges=band_edges)
    print(f"Marginal result: {len(marginal_signals)} signals appended from {len(marginals)} subband(s)\n", flush=True)

    # Joint-run input checks; full arrays are printed only if a check fails.
    s = np.asarray(jax.device_get(signals))
    b = np.asarray(jax.device_get(bounds))
    lo = b[:, [0, 2]]  # f_lo, Q_lo
    hi = b[:, [1, 3]]  # f_hi, Q_hi
    finite = bool(np.isfinite(s).all() and np.isfinite(b).all())
    ordered = bool(np.all(lo < hi))
    within = (s >= lo) & (s <= hi)

    print(
        f"[joint] NUTS inputs: {len(s)} signals ({2 * len(s)} parameters), bounds shape={b.shape}\n"
        f"[joint]   finite={finite}, bounds ordered={ordered}, signals within bounds={bool(within.all())}\n",
        flush=True,
    )

    if not (finite and ordered and within.all()):
        print("signals:\n", s, "\nbounds:\n", b, "\nper-signal in-bounds:\n", within, "\n", flush=True)

    # The joint run always uses one chain, leaving it as much memory as possible.
    print(f"[joint] Starting NUTS at t={perf_counter() - start_time:.2f}s (warmup={warmup}, sample={sample}, chains=1)\n", flush=True)
    nuts_start = perf_counter()
    try:
        nuts_result, bounds, nuts_diagnostics = nuts(t, d, B, signals, bounds, warmup, sample, 1, return_diagnostics=True, tag="[joint]", sample_seconds=sample_seconds, transients=transients)

        # JAX may dispatch work asynchronously; wait before stopping the timer.
        nuts_result = jax.tree_util.tree_map(
            lambda x: x.block_until_ready()
            if hasattr(x, "block_until_ready") else x,
            nuts_result,
        )
        print(f"[joint] NUTS returned in {perf_counter() - nuts_start:.2f}s\n", flush=True)
    except Exception as error:
        out_of_memory = isinstance(error, MemoryError) or "RESOURCE_EXHAUSTED" in str(error) or "out of memory" in str(error).lower()

        if out_of_memory:
            print(
                f"[joint] NUTS ran out of memory after {perf_counter() - nuts_start:.2f}s with {2 * len(s)} parameters.\n"
                f"[joint] Marginal results are saved in {path / 'marginal_result'}; skipping the joint result.\n"
                f"Dracula completed (without joint result) in {perf_counter() - start_time:.2f} seconds",
                flush=True,
            )
            return

        print(f"[joint] NUTS failed after {perf_counter() - nuts_start:.2f}s\n", flush=True)
        traceback.print_exc()
        raise

    signals = nuts_result

    log_prob, glob_ll, noise_variance, snr, k2, fs, Qs, fs_unc, Qs_unc, amplitudes, phases, covariance, vif, bic, score = get_statistics(t, d, B, signals, f_min, f_max, Q_min, Q_max, max_condition=max_condition, transients=transients, selection=selection)
    model = get_model(t, d, signals, transients)
    full_variance = get_posterior_variance(t, d, B, signals, transients)
    covariance, signal_scale, subband_index = get_subband_scaled_covariance(signals, covariance, band_edges, subband_variances, full_variance)

    save_iteration_diagnostics(path / "joint_result", signals, noise_variance, snr, log_prob, glob_ll, bic, k2)
    save_signal_diagnostics(path / "joint_result", fs, Qs, fs_unc * signal_scale, Qs_unc * signal_scale, amplitudes, phases, vif)
    save_joint_uncertainties(path / "joint_result", fs, Qs, fs_unc, Qs_unc, signal_scale, subband_index)
    if nuts_diagnostics is not None:                            # None with REFINE_MODE = "map" (no sampling)
        save_nuts_diagnostics(path / "joint_result", nuts_diagnostics, fs_unc, Qs_unc)
        print_nuts_diagnostics(nuts_diagnostics, tag="[joint]")
    plot_time_series("Time Series", path / "joint_result" / f"time_series_{len(signals)}.png", t, d, signals, model=model)
    plot_fourier_space(f"Fourier Space {len(signals)} Signal Model", path / "joint_result" / f"fourier_space_{len(signals)}.png", t, d, f_min, f_max, signals, core_edges=band_edges, edges_label="Subband boundaries", transients=transients)
    plot_fourier_space(f"Fourier Space {len(signals)} Signal Model", path / "joint_result" / f"fourier_space_{len(signals)}_model.png", t, model, f_min, f_max, core_edges=band_edges, edges_label="Subband boundaries")
    plot_signal_space(f"f-Q Diagram {len(signals)} Signal Model", path / "joint_result" / f"signal_space_{len(signals)}.png", fs, Qs, fs_unc * signal_scale, Qs_unc * signal_scale, core_edges=band_edges, f_range=(f_min, f_max), edges_label="Subband boundaries")
    plot_covariance(f"Parameter Correlation {len(signals)} Signal Model", path / "joint_result" / f"covariance_{len(signals)}.png", signals, covariance, edges=band_edges)

    print(f"Dracula completed in {perf_counter() - start_time:.2f} seconds")

    return

DATASET_KEYS = ("type", "event", "network", "station", "channel")
OBSOLETE_CONFIG_KEYS = ("ringing_db", "max_trim_hours", "model_error_db")

def parse_arguments():
    """Command line: the dataset (type, event, network, station, optional channel) and the config file.

    The config file holds the method settings shared by every dataset. Dataset keys may still be in
    it (older configs); a command-line value overrides them.
    """
    parser = argparse.ArgumentParser(description="BATS/DRACULA: Bayesian decomposition of a normal-mode record into damped sinusoids.")
    parser.add_argument("--type", choices=("observed", "synthetic", "prem"), help="data type (directory under the data root)")
    parser.add_argument("--event", help="event name (directory under <type>/)")
    parser.add_argument("--network", help="network code, e.g. II")
    parser.add_argument("--station", help="station code, e.g. BFO")
    parser.add_argument("--channel", help="channel code, e.g. LHZ (optional; part of the data file name when given)")
    parser.add_argument("--config", default="config.toml", help="method settings (default: config.toml)")
    parser.add_argument("--output-dir", default=None, help=f"directory in which the run directory is created (default: runs/ in the enclosing {REPOSITORY_NAME} directory)")
    parser.add_argument("--refine-mode", choices=("nuts+map", "map", "nuts"), default=None,
                        help="refinement at each checkpoint (default: the BATS_REFINE_MODE environment variable, else nuts+map)")
    parser.add_argument("--data-root", default=None, help=f"directory holding <type>/<event>/ (default: the enclosing {REPOSITORY_NAME} directory)")
    return parser.parse_args()

if __name__ == "__main__":
    arguments = parse_arguments()
    if arguments.refine_mode is not None:
        # Set for this process and for every worker it spawns (they re-import this module).
        os.environ["BATS_REFINE_MODE"] = arguments.refine_mode
        REFINE_MODE = arguments.refine_mode
    config_file = Path(arguments.config)

    with config_file.open("rb") as f:
        config = tomllib.load(f)

    obsolete = [key for key in OBSOLETE_CONFIG_KEYS if key in config]
    if obsolete:
        print(f"Ignoring obsolete config key(s) {', '.join(obsolete)}: the filter transients are now modelled exactly, "
              f"so there is no filter trim or model-error floor. Set trim_seconds (front only, physical) instead.", flush=True)
    if "trim_seconds" not in config:
        print(f"No trim_seconds in {config_file}; using {DEFAULT_TRIM_SECONDS:g} s (no front trim).", flush=True)

    dataset = {key: getattr(arguments, key) if getattr(arguments, key) is not None else config.get(key) for key in DATASET_KEYS}
    missing = [key for key in DATASET_KEYS[:4] if dataset[key] is None]
    if missing:
        raise SystemExit(f"Missing dataset argument(s): {', '.join('--' + key for key in missing)} (not given on the command line or in {config_file}).")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [dataset["type"], dataset["event"], dataset["network"], dataset["station"]] + ([dataset["channel"]] if dataset["channel"] else [])
    job = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID"))
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    suffix = f"_{job}" + (f"_{task}" if task is not None else "") if job else ""
    name = "dracula_" + "_".join(parts) + f"_{REFINE_MODE.replace('+', '_')}_{timestamp}{suffix}"
    output_dir = Path(arguments.output_dir) if arguments.output_dir is not None else get_repository_root() / "runs"
    path = output_dir.resolve() / name
    path.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(config_file, path / "config.txt")
    with (path / "config.txt").open("a") as f:
        f.write(f"\n# Refinement (BATS_REFINE_MODE / --refine-mode)\nrefine_mode = \"{REFINE_MODE}\"\n")
        f.write("\n# Dataset (command line)\n" + "".join(f"{key} = {dataset[key]!r}\n".replace("'", '"') for key in DATASET_KEYS if dataset[key] is not None))
    shutil.copyfile(Path(__file__).resolve(), path / "bats_used.py")     # the exact code that produced this run

    run(
        type=dataset["type"],
        event=dataset["event"],
        network=dataset["network"],
        station=dataset["station"],
        channel=dataset["channel"],
        data_root=arguments.data_root,
        f_min=config["f_min"],
        f_max=config["f_max"],
        Q_min=config["Q_min"],
        Q_max=config["Q_max"],
        f_points=config["f_points"],
        Q_points=config["Q_points"],

        f_margin=config["f_margin"],
        log_Q_margin=config["log_Q_margin"],

        depth=config["depth"],
        warmup=config["warmup"],
        sample=config["sample"],

        devices=config["devices"],
        cores=config["cores"],

        diagnostics=config["diagnostics"],
        signal_step=config["signal_step"],
        subbands=config["subbands"],

        path=path,

        min_novelty=config.get("min_novelty", 0.1),
        prune=config.get("prune", True),
        fit_edge_gain=config.get("fit_edge_gain", DEFAULT_FIT_EDGE_GAIN),
        trim_seconds=float(config.get("trim_seconds", DEFAULT_TRIM_SECONDS)),
        filter_order=config.get("filter_order", DEFAULT_FILTER_ORDER),
        core_gain=config.get("core_gain", DEFAULT_CORE_GAIN),
        max_condition=config.get("max_condition", DEFAULT_MAX_CONDITION),
        sample_seconds=config.get("sample_seconds", None),
        downsample=config.get("downsample", True),
        selection=config.get("selection", DEFAULT_SELECTION),
    )
