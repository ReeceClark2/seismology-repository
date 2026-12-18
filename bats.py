import os
import re
import sys
import pickle
import threading
import traceback
import subprocess
from dataclasses import dataclass, replace
from functools import partial
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy.linalg
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer.hmc import hmc
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, least_squares
from scipy.signal import butter, sosfiltfilt, sosfreqz
from scipy.special import gammaln

jax.config.update("jax_enable_x64", True)
_cache_dir = os.environ.get("BAT_SIGNAL_CACHE")
if not _cache_dir:
    _cache_base = (
        os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
        if os.name == "nt"
        else os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    )
    _cache_dir = os.path.join(_cache_base, "bat-signal", "jax")
if _cache_dir.lower() != "none":
    jax.config.update("jax_compilation_cache_dir", _cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

TRANSIENT_RANK_TOLERANCE = 1e-10
GRAM_JITTER = 1e-12
EDGE_POINTS = 100
BRETTHORST_RATIO_DELTA = 50.0
BRETTHORST_RATIO_SIGMA = 100.0
MAP_BOUND_TOLERANCE = 1e-3
MAP_MAX_EVALUATIONS = 200
BOX_INTERIOR = 1e-6
BLOCK_PAD = 8
BLOCK_STEP_SIZE = 0.5
MAX_TREE_DEPTH = 7


@dataclass
class domain:
    f_fit_min: float
    f_fit_max: float
    f_filter_min: float
    f_filter_max: float
    f_core_min: float
    f_core_max: float
    Q_min: float
    Q_max: float


jax.tree_util.register_dataclass(
    domain,
    data_fields=[
        "f_fit_min",
        "f_fit_max",
        "f_filter_min",
        "f_filter_max",
        "f_core_min",
        "f_core_max",
        "Q_min",
        "Q_max",
    ],
    meta_fields=[],
)


@dataclass
class subband_filter:
    sos: np.ndarray
    poles: np.ndarray
    fs: float
    B_eff: float


@dataclass
class transients:
    z: np.ndarray
    tau: np.ndarray
    basis: np.ndarray
    raw_to_basis: np.ndarray


jax.tree_util.register_dataclass(
    transients, data_fields=["z", "tau", "basis", "raw_to_basis"], meta_fields=[]
)


@dataclass
class subband_hyper:
    filter_order: int
    signal_step: int
    depth: int | None
    coupling_condition: float
    max_block: int | None
    max_condition: float
    f_points: int
    Q_points: int
    block_warmup: int
    final_warmup: int
    draws: int
    chains: int
    return_draws: bool
    logging: bool
    seed: np.random.SeedSequence


@dataclass
class subband_task:
    t: np.ndarray
    d: np.ndarray
    N: float

    domain: domain

    subband_filter: subband_filter

    transients: transients

    subband_hyper: subband_hyper


@dataclass
class block_problem:
    t: np.ndarray
    r_fixed: np.ndarray
    rss_fixed: float
    sum_sq: float
    half_m_minus_N: float
    z_fixed: np.ndarray
    fixed_mask: np.ndarray
    fixed_cholesky: np.ndarray
    fixed_scale: np.ndarray
    transients: transients
    lower: np.ndarray
    width: np.ndarray


jax.tree_util.register_dataclass(
    block_problem,
    data_fields=[
        "t",
        "r_fixed",
        "rss_fixed",
        "sum_sq",
        "half_m_minus_N",
        "z_fixed",
        "fixed_mask",
        "fixed_cholesky",
        "fixed_scale",
        "transients",
        "lower",
        "width",
    ],
    meta_fields=[],
)


@dataclass
class checkpoint:
    signals: np.ndarray
    score: float | None
    refined: bool


@dataclass
class subband_result:
    f: np.ndarray
    Q: np.ndarray
    A: np.ndarray
    phi: np.ndarray
    f_std: np.ndarray
    Q_std: np.ndarray
    A_std: np.ndarray
    phi_std: np.ndarray
    VIF: np.ndarray
    SNR: np.ndarray
    noise_variance: float
    condition_number: float
    score_trajectory: np.ndarray
    sampler_diagnostics: dict
    draws: dict | None


@dataclass
class results:
    f: np.ndarray
    Q: np.ndarray
    A: np.ndarray
    phi: np.ndarray
    f_std: np.ndarray
    Q_std: np.ndarray
    A_std: np.ndarray
    phi_std: np.ndarray
    VIF: np.ndarray
    subband: np.ndarray
    SNR: np.ndarray
    noise_variance: np.ndarray
    subband_results: list
    t0: float


def get_domains(
    t,
    d,
    fs,
    f_min,
    f_max,
    Q_min,
    Q_max,
    subbands,
    filter_order,
    core_gain,
    fit_gain,
):
    """
    Parameters
    ----------
    t : np.ndarray
        Sample times (s), shape (n,), starting at 0.
    d : np.ndarray
        Data, shape (n,).
    fs : float
        Sampling rate (Hz).
    f_min, f_max : float
        Frequency range analyzed (Hz); the outer core edges.
    Q_min, Q_max : float
        Quality-factor prior range.
    subbands : int
        Number of subbands.
    filter_order : int
        Butterworth filter order.
    core_gain : float
        Minimum zero-phase gain |H|^2 at each core edge.
    fit_gain : float
        Zero-phase gain |H|^2 at which each fit band ends.

    Returns
    -------
    list of domain
        One domain per subband, in order of increasing frequency.

    Notes
    -----
    TODO
    """
    full_domain = get_domain(
        f_min, f_max, Q_min, Q_max, fs, filter_order, core_gain, fit_gain
    )
    t_band, d_band, N, _, band_transients = prepare_band(
        t, d, fs, full_domain, filter_order
    )
    edges = get_core_edges(
        t_band,
        d_band,
        N,
        band_transients,
        f_min,
        f_max,
        Q_min,
        Q_max,
        subbands,
        EDGE_POINTS,
        EDGE_POINTS,
    )

    return [
        get_domain(
            f_core_min,
            f_core_max,
            Q_min,
            Q_max,
            fs,
            filter_order,
            core_gain,
            fit_gain,
        )
        for f_core_min, f_core_max in zip(edges[:-1], edges[1:])
    ]


def get_domain(
    f_core_min, f_core_max, Q_min, Q_max, fs, filter_order, core_gain, fit_gain
):
    """
    Parameters
    ----------
    f_core_min, f_core_max : float
        Core edges (Hz).
    Q_min, Q_max : float
        Quality-factor prior range.
    fs : float
        Sampling rate (Hz).
    filter_order : int
        Butterworth filter order.
    core_gain : float
        Minimum zero-phase gain |H|^2 at each core edge.
    fit_gain : float
        Zero-phase gain |H|^2 at which the fit band ends.

    Returns
    -------
    domain
        Core, filter and fit ranges (Hz) and the Q range.

    Notes
    -----
    TODO
    """
    f_filter_min, f_filter_max = get_filter_band(
        f_core_min, f_core_max, fs, filter_order, core_gain
    )
    f_fit_min, f_fit_max = get_fit_band(
        f_filter_min, f_filter_max, fs, filter_order, fit_gain
    )

    return domain(
        f_fit_min=f_fit_min,
        f_fit_max=f_fit_max,
        f_filter_min=f_filter_min,
        f_filter_max=f_filter_max,
        f_core_min=f_core_min,
        f_core_max=f_core_max,
        Q_min=Q_min,
        Q_max=Q_max,
    )


def get_core_edges(
    t, d, N, transients, f_min, f_max, Q_min, Q_max, subbands, f_points, Q_points
):
    """
    Parameters
    ----------
    t : np.ndarray
        Sample times (s), shape (n,), of the full-band filtered and
        decimated record.
    d : np.ndarray
        Full-band filtered and decimated data, shape (n,).
    N : int
        Effective number of samples of the full-band record.
    transients : transients
        Full-band filter transients on t.
    f_min, f_max : float
        Frequency range analyzed (Hz).
    Q_min, Q_max : float
        Quality-factor prior range.
    subbands : int
        Number of subbands.
    f_points, Q_points : int
        Grid size (f, Q) of each edge search.

    Returns
    -------
    np.ndarray
        Core edges (Hz), shape (subbands + 1,), from f_min to f_max.

    Notes
    -----
    TODO
    """
    edges = np.linspace(f_min, f_max, subbands + 1)
    half_width = (f_max - f_min) / (4 * subbands)
    no_signals = np.empty((0, 2))

    for ind in range(1, subbands):
        f_space, Q_space, log_prob_space = get_probability_surface(
            t,
            d,
            N,
            transients,
            edges[ind] - half_width,
            edges[ind] + half_width,
            Q_min,
            Q_max,
            f_points,
            Q_points,
            no_signals,
        )
        edges[ind] = f_space[np.argmin(np.min(log_prob_space, axis=1))]

    return edges


def get_filter_band(f_core_min, f_core_max, fs, filter_order, core_gain):
    """
    Parameters
    ----------
    f_core_min, f_core_max : float
        Core edges (Hz).
    fs : float
        Sampling rate (Hz).
    filter_order : int
        Butterworth filter order.
    core_gain : float
        Minimum zero-phase gain |H|^2 at each core edge.

    Returns
    -------
    f_filter_min, f_filter_max : float
        Bandpass edges (Hz).

    Notes
    -----
    TODO
    """
    width = f_core_max - f_core_min
    lower_limit = 0.5 * f_core_min
    upper_limit = 0.45 * fs

    def get_edge_gains(f_low, f_high):
        sos = butter(
            filter_order, [f_low, f_high], btype="bandpass", fs=fs, output="sos"
        )
        _, response = sosfreqz(sos, worN=[f_core_min, f_core_max], fs=fs)
        return np.abs(response) ** 2

    def get_smallest_widening(deficit, k_limit):
        if deficit(0.0) >= 0:
            return 0.0
        k_high = min(0.25, k_limit)
        while deficit(k_high) < 0 and k_high < k_limit:
            k_high = min(2 * k_high, k_limit)
        if deficit(k_high) < 0:
            return k_limit
        return brentq(deficit, 0.0, k_high, xtol=1e-7)

    k_lower_limit = (f_core_min - lower_limit) / width
    k_upper_limit = (upper_limit - f_core_max) / width
    f_filter_min, f_filter_max = f_core_min, f_core_max

    for _ in range(20):
        k_upper = get_smallest_widening(
            lambda k: (
                get_edge_gains(f_filter_min, f_core_max + k * width)[1] - core_gain
            ),
            k_upper_limit,
        )
        new_max = f_core_max + k_upper * width
        k_lower = get_smallest_widening(
            lambda k: get_edge_gains(f_core_min - k * width, new_max)[0] - core_gain,
            k_lower_limit,
        )
        new_min = f_core_min - k_lower * width
        converged = (
            abs(new_min - f_filter_min) < 1e-9 * width
            and abs(new_max - f_filter_max) < 1e-9 * width
        )
        f_filter_min, f_filter_max = new_min, new_max
        if converged:
            break

    return f_filter_min, f_filter_max


def get_fit_band(f_filter_min, f_filter_max, fs, filter_order, fit_gain):
    """
    Parameters
    ----------
    f_filter_min, f_filter_max : float
        Bandpass edges (Hz).
    fs : float
        Sampling rate (Hz).
    filter_order : int
        Butterworth filter order.
    fit_gain : float
        Zero-phase gain |H|^2 at which the fit band ends.

    Returns
    -------
    f_fit_min, f_fit_max : float
        Fit band edges (Hz).

    Notes
    -----
    TODO
    """
    if fit_gain >= 0.5:
        return f_filter_min, f_filter_max
    sos = butter(
        filter_order,
        [f_filter_min, f_filter_max],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    def get_excess(f):
        _, response = sosfreqz(sos, worN=[f], fs=fs)
        return float(np.abs(response[0]) ** 2) - fit_gain

    lower_limit, upper_limit = 0.5 * f_filter_min, 0.45 * fs
    if get_excess(lower_limit) > 0:
        f_fit_min = lower_limit
    else:
        f_fit_min = brentq(get_excess, lower_limit, f_filter_min, xtol=1e-12)
    if get_excess(upper_limit) > 0:
        f_fit_max = upper_limit
    else:
        f_fit_max = brentq(get_excess, f_filter_max, upper_limit, xtol=1e-12)

    return f_fit_min, f_fit_max


def get_subband_filter(domain, fs, filter_order):
    """
    Parameters
    ----------
    domain : domain
        Subband ranges; uses f_filter_min and f_filter_max (Hz).
    fs : float
        Sampling rate (Hz) of the data to be filtered.
    filter_order : int
        Butterworth filter order.

    Returns
    -------
    subband_filter
        Second-order sections, shape (filter_order, 6); digital poles,
        shape (2 * filter_order,), complex; sampling rate fs (Hz);
        effective bandwidth B_eff (Hz).

    Notes
    -----
    TODO
    """
    band = [domain.f_filter_min, domain.f_filter_max]
    sos = butter(filter_order, band, btype="bandpass", fs=fs, output="sos")
    _, poles, _ = butter(filter_order, band, btype="bandpass", fs=fs, output="zpk")

    nyquist = 0.5 * fs
    width = domain.f_filter_max - domain.f_filter_min
    frequencies = np.linspace(
        0.0, nyquist, max(200_001, int(400 * nyquist / width) + 1)
    )
    _, response = sosfreqz(sos, worN=frequencies, fs=fs)
    power = np.abs(response) ** 4
    integrate = getattr(np, "trapezoid", None) or np.trapz
    B_eff = float(integrate(power, frequencies) ** 2 / integrate(power**2, frequencies))

    return subband_filter(
        sos=sos, poles=np.asarray(poles, dtype=complex), fs=float(fs), B_eff=B_eff
    )


def get_decimation(domain, fs):
    """
    Find safe decimation factor for the provided domain and
    corresponding sampling rate.

    The required sampling rate pads the Nyquist frequency by 1.25x to
    keep the fit band inside the Nyquist frequency. The factor is the
    ratio of the current sampling rate to the required sampling rate,
    providing an appropriate decimation factor. The factor is rounded
    down since decimation should be provided in integer amounts and ceil
    would decimate too much.

    Parameters
    ----------
    domain : domain
        Subband frequency ranges; uses f_fit_max (Hz).
    fs : float
        Sampling rate (Hz).

    Returns
    -------
    int
        Decimation factor k (keep every k-th sample), at least 1.

    Notes
    -----
    TODO: add reference
    """
    fs_required = 2.5 * domain.f_fit_max
    return max(1, int(np.floor(fs / fs_required)))


def filter_data(t, d, subband_filter, factor):
    """
    Parameters
    ----------
    t : np.ndarray
        Sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    subband_filter : subband_filter
        Bandpass applied forward and backward (zero phase).
    factor : int
        Decimation factor (keep every factor-th sample).

    Returns
    -------
    t : np.ndarray
        Decimated sample times (s).
    d : np.ndarray
        Filtered, decimated data.

    Notes
    -----
    TODO
    """
    d_filtered = sosfiltfilt(subband_filter.sos, d)

    return t[::factor], d_filtered[::factor]


def get_transients(t, subband_filter):
    """
    Parameters
    ----------
    t : np.ndarray
        Sample times (s), shape (n,), of the filtered and decimated
        record.
    subband_filter : subband_filter
        Filter whose poles set the transients.

    Returns
    -------
    transients
        Complex rates z (1/s) and anchor times tau (s), each of shape
        (K_raw/2,); orthonormal basis, shape (n, K); raw-to-basis map,
        shape (K_raw, K).

    Notes
    -----
    TODO
    """
    rates = np.log(subband_filter.poles) * subband_filter.fs
    upper = rates[rates.imag > 0]
    z = np.concatenate((upper, -upper))
    tau = np.concatenate((np.full(len(upper), t[0]), np.full(len(upper), t[-1])))

    raw = np.exp(z[:, None] * (t[None, :] - tau[:, None]))
    psi = np.concatenate((raw.real, raw.imag))
    u, singular_values, vt = np.linalg.svd(psi.T, full_matrices=False)
    keep = singular_values > TRANSIENT_RANK_TOLERANCE * singular_values[0]

    return transients(
        z=z,
        tau=tau,
        basis=u[:, keep],
        raw_to_basis=vt[keep].T / singular_values[keep][None, :],
    )


def get_effective_samples(t, subband_filter, transients):
    """
    Parameters
    ----------
    t : np.ndarray
        Sample times (s), shape (n,).
    subband_filter : subband_filter
        Filter; uses B_eff (Hz).
    transients : transients
        Transients; uses the basis rank K.

    Returns
    -------
    int
        Effective number of samples N.

    Notes
    -----
    TODO
    """
    T = t[-1] - t[0]

    return int(2 * T * subband_filter.B_eff) - transients.basis.shape[1]


def prepare_band(t, d, fs, domain, filter_order):
    """
    Parameters
    ----------
    t : np.ndarray
        Sample times (s), shape (n,), starting at 0.
    d : np.ndarray
        Data, shape (n,).
    fs : float
        Sampling rate (Hz).
    domain : domain
        Band ranges.
    filter_order : int
        Butterworth filter order.

    Returns
    -------
    t_band : np.ndarray
        Filtered, decimated sample times (s).
    d_band : np.ndarray
        Filtered, decimated data.
    N : int
        Effective number of samples.
    band_filter : subband_filter
        The band's filter.
    band_transients : transients
        The band's filter transients on t_band.

    Notes
    -----
    TODO
    """
    band_filter = get_subband_filter(domain, fs, filter_order)
    factor = get_decimation(domain, fs)
    t_band, d_band = filter_data(t, d, band_filter, factor)
    band_transients = get_transients(t_band, band_filter)
    N = get_effective_samples(t_band, band_filter, band_transients)

    return t_band, d_band, N, band_filter, band_transients


def get_subband_task(t, d, fs, domain, subband_hyper):
    """
    Parameters
    ----------
    t : np.ndarray
        Sample times (s), shape (n,), starting at 0.
    d : np.ndarray
        Data, shape (n,).
    fs : float
        Sampling rate (Hz).
    domain : domain
        Subband ranges.
    subband_hyper : subband_hyper
        Settings and seed for this subband.

    Returns
    -------
    subband_task
        Everything a worker needs to process the subband.

    Notes
    -----
    TODO
    """
    t_subband, d_subband, N, band_filter, subband_transients = prepare_band(
        t, d, fs, domain, subband_hyper.filter_order
    )

    return subband_task(
        t=t_subband,
        d=d_subband,
        N=N,
        domain=domain,
        subband_filter=band_filter,
        transients=subband_transients,
        subband_hyper=subband_hyper,
    )


def get_rates(signals, xp=np):
    """
    Parameters
    ----------
    signals : np.ndarray
        Signals (f, Q), shape (s, 2); f in Hz.
    xp : module, default numpy
        Array module (numpy or jax.numpy).

    Returns
    -------
    np.ndarray
        Complex rates z = -pi f / Q + 2 pi i f (1/s), shape (s,).

    Notes
    -----
    TODO
    """
    return -xp.pi * signals[:, 0] / signals[:, 1] + 2j * xp.pi * signals[:, 0]


def get_geometric_sums(t, za, ta, zb, tb, xp=np):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    za, zb : np.ndarray
        Complex rates (1/s), broadcastable against each other.
    ta, tb : np.ndarray
        Anchor times (s), broadcastable like za and zb.
    xp : module, default numpy
        Array module (numpy or jax.numpy).

    Returns
    -------
    np.ndarray
        Sums over t of exp(za (t - ta) + zb (t - tb)), with the
        broadcast shape of the inputs.

    Notes
    -----
    TODO
    """
    n = t.shape[0]
    dt = t[1] - t[0]
    u = za + zb
    growing = xp.real(u) > 0
    anchor = xp.where(growing, t[0] + (n - 1) * dt, t[0])
    log_peak = za * (anchor - ta) + zb * (anchor - tb)
    q = xp.where(growing, -u, u) * dt
    q = xp.real(q) + 1j * (xp.imag(q) - 2 * xp.pi * xp.round(xp.imag(q) / (2 * xp.pi)))
    zero = q == 0
    series = xp.where(zero, n, xp.expm1(n * q) / xp.where(zero, 1, xp.expm1(q)))
    return xp.exp(log_peak) * series


def get_cross_gram(t, z1, z2, tau1=None, tau2=None, xp=np):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    z1, z2 : np.ndarray
        Complex rates (1/s) of the two sets of functions, shapes (s1,)
        and (s2,).
    tau1, tau2 : np.ndarray, optional
        Anchor times (s) of the two sets, shapes (s1,) and (s2,); zero
        if None.
    xp : module, default numpy
        Array module (numpy or jax.numpy).

    Returns
    -------
    np.ndarray
        Inner products between the real and imaginary parts of the
        functions exp(z1 (t - tau1)) and exp(z2 (t - tau2)), shape (2
        s1, 2 s2), in blocks [[cc, cs], [sc, ss]].

    Notes
    -----
    TODO
    """
    tau1 = xp.zeros(z1.shape[0]) if tau1 is None else tau1
    tau2 = xp.zeros(z2.shape[0]) if tau2 is None else tau2
    za, ta = z1[:, None], tau1[:, None]
    zb, tb = z2[None, :], tau2[None, :]
    A = get_geometric_sums(t, za, ta, zb, tb, xp=xp)
    C = get_geometric_sums(t, za, ta, xp.conj(zb), tb, xp=xp)
    cc = 0.5 * xp.real(A + C)
    cs = 0.5 * xp.imag(A - C)
    sc = 0.5 * xp.imag(A + C)
    ss = 0.5 * xp.real(C - A)
    return xp.concatenate(
        (xp.concatenate((cc, cs), axis=1), xp.concatenate((sc, ss), axis=1)), axis=0
    )


def get_gram(t, z, xp=np):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    z : np.ndarray
        Complex rates (1/s), shape (s,).
    xp : module, default numpy
        Array module (numpy or jax.numpy).

    Returns
    -------
    np.ndarray
        Symmetric Gram matrix of the real basis of exp(z t), shape (2 s,
        2 s).

    Notes
    -----
    TODO
    """
    gram = get_cross_gram(t, z, z, xp=xp)
    return 0.5 * (gram + gram.T)


def get_transient_overlap(t, z, transients, xp=np):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    z : np.ndarray
        Complex rates (1/s), shape (s,).
    transients : transients
        Filter transients on t.
    xp : module, default numpy
        Array module (numpy or jax.numpy).

    Returns
    -------
    np.ndarray
        Inner products of the real basis of exp(z t) with the transient
        basis, shape (2 s, K).

    Notes
    -----
    TODO
    """
    raw = get_cross_gram(
        t, z, xp.asarray(transients.z), tau2=xp.asarray(transients.tau), xp=xp
    )
    return raw @ xp.asarray(transients.raw_to_basis)


def get_equilibrated_cholesky(gram, jitter=GRAM_JITTER, xp=np):
    """
    Parameters
    ----------
    gram : np.ndarray
        Symmetric positive semi-definite matrix, shape (k, k).
    jitter : float, default GRAM_JITTER
        Ridge added to the unit-diagonal matrix.
    xp : module, default numpy
        Array module (numpy or jax.numpy).

    Returns
    -------
    L : np.ndarray
        Lower Cholesky factor of D^-1 gram D^-1 + jitter I, shape (k,
        k).
    D : np.ndarray
        Square roots of the diagonal of gram, shape (k,).

    Notes
    -----
    TODO
    """
    D = xp.sqrt(xp.maximum(xp.diag(gram), xp.finfo(float).tiny))
    scaled = gram / xp.outer(D, D) + jitter * xp.eye(gram.shape[0])
    return xp.linalg.cholesky(scaled), D


def get_residual(t, d, signals, transients):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    signals : np.ndarray
        Signals (f, Q), shape (s, 2); may be empty.
    transients : transients
        Filter transients on t.

    Returns
    -------
    np.ndarray
        d minus the least-squares fit of the signals and transients,
        with all amplitudes free, shape (n,).

    Notes
    -----
    TODO
    """
    return np.asarray(get_projection_pieces(t, d, signals, transients)[2])


def get_projection_pieces(t, d, signals, transients):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    signals : jax.Array
        Signals (f, Q), shape (s, 2); may be empty.
    transients : transients
        Filter transients on t.

    Returns
    -------
    E : jax.Array
        Complex basis exp(z t), shape (s, n).
    c : jax.Array
        Complex amplitudes beta_cos - i beta_sin, shape (s,).
    r : jax.Array
        d minus the least-squares fit of the signals and transients,
        with all amplitudes free, shape (n,).
    L : jax.Array
        Lower Cholesky factor of the equilibrated Gram matrix of the
        signals with the transient span removed, shape (2 s, 2 s).
    D : jax.Array
        Square roots of that Gram matrix's diagonal, shape (2 s,).

    Notes
    -----
    TODO
    """
    z = get_rates(signals, xp=jnp)
    E = jnp.exp(z[:, None] * t[None, :])
    Ed = E @ d
    overlap = get_transient_overlap(t, z, transients, xp=jnp)
    d_transient = transients.basis.T @ d
    gram = get_gram(t, z, xp=jnp) - overlap @ overlap.T
    gram = 0.5 * (gram + gram.T)
    h = jnp.concatenate((Ed.real, Ed.imag)) - overlap @ d_transient
    L, D = get_equilibrated_cholesky(gram, xp=jnp)
    beta = jax.scipy.linalg.cho_solve((L, True), h / D) / D
    s = signals.shape[0]
    c = beta[:s] - 1j * beta[s:]
    model = jnp.real(E.T @ c)
    model = model + transients.basis @ (d_transient - overlap.T @ beta)
    return E, c, d - model, L, D


@jax.custom_jvp
def get_stable_rss(t, d, signals, transients):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    signals : jax.Array
        Signals (f, Q), shape (s, 2); may be empty.
    transients : transients
        Filter transients on t.

    Returns
    -------
    jax.Array
        Residual sum of squares of the joint fit of the signals and
        transients, scalar.

    Notes
    -----
    TODO
    """
    return jnp.sum(get_projection_pieces(t, d, signals, transients)[2] ** 2)


@get_stable_rss.defjvp
def get_stable_rss_jvp(primals, tangents):
    """
    Parameters
    ----------
    primals : tuple
        (t, d, signals, transients) as in get_stable_rss.
    tangents : tuple
        Tangents of the primals; only the signals' tangent is used.

    Returns
    -------
    rss : jax.Array
        Residual sum of squares, scalar.
    rss_dot : jax.Array
        Directional derivative of rss along the signals' tangent,
        scalar.

    Notes
    -----
    TODO
    """
    t, d, signals, transients = primals
    signals_dot = tangents[2]
    E, c, r = get_projection_pieces(t, d, signals, transients)[:3]
    f, Q = signals[:, 0], signals[:, 1]
    w = c * (E @ (t * r))
    grad_f = -2.0 * jnp.real(w * (-jnp.pi / Q + 2j * jnp.pi))
    grad_Q = -2.0 * jnp.real(w * (jnp.pi * f / Q**2))
    rss_dot = grad_f @ signals_dot[:, 0] + grad_Q @ signals_dot[:, 1]
    return jnp.sum(r**2), rss_dot


def get_log_prob(t, d, N, signals, transients):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    N : int
        Effective number of samples.
    signals : jax.Array
        Signals (f, Q), shape (s, 2); may be empty.
    transients : transients
        Filter transients on t.

    Returns
    -------
    jax.Array
        Log posterior of the signals' (f, Q) up to a constant, scalar.

    Notes
    -----
    TODO
    """
    m = 2 * signals.shape[0]
    d_perp = d - transients.basis @ (transients.basis.T @ d)
    sum_sq = jnp.sum(d_perp**2)
    rss = get_stable_rss(t, d, signals, transients)
    rss = jnp.maximum(rss, jnp.finfo(float).eps * sum_sq)
    return 0.5 * (m - N) * jnp.log(rss / sum_sq)


def get_fisher_precision(t, d, N, signals, transients):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    N : int
        Effective number of samples.
    signals : np.ndarray
        Signals (f, Q), shape (s, 2); may be empty.
    transients : transients
        Filter transients on t.

    Returns
    -------
    np.ndarray
        Precision of (f, log Q), shape (2 s, 2 s), interleaved [f_1, log
        Q_1, f_2, log Q_2, ...] in the order of signals.

    Notes
    -----
    TODO
    """
    s = signals.shape[0]
    if s == 0:
        return np.zeros((0, 0))
    pieces = get_projection_pieces(t, d, signals, transients)[:3]
    E, c, r = (np.asarray(x) for x in pieces)
    f, Q = signals[:, 0], signals[:, 1]
    basis = transients.basis
    G = np.concatenate((E.real, E.imag))
    U = np.linalg.qr((G - (G @ basis) @ basis.T).T)[0]
    weights = c[:, None] * t[None, :] * E
    dmu_df = np.real(weights * (-np.pi / Q + 2j * np.pi)[:, None])
    dmu_dlogQ = np.real(weights * (np.pi * f / Q)[:, None])
    J = np.stack((dmu_df, dmu_dlogQ), axis=1).reshape(2 * s, -1).T
    J = J - basis @ (basis.T @ J)
    J = J - U @ (U.T @ J)
    rss = max(float(r @ r), np.finfo(float).tiny)
    precision = (N - 2 * s) * (J.T @ J) / rss
    return 0.5 * (precision + precision.T)


def get_condition_number(t, signals):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    signals : np.ndarray
        Signals (f, Q), shape (s, 2); may be empty.

    Returns
    -------
    float
        2-norm condition number of the column-normalized basis; 1 for no
        signals.

    Notes
    -----
    TODO
    """
    if signals.shape[0] == 0:
        return 1.0
    gram = get_gram(t, get_rates(signals))
    D = np.sqrt(np.maximum(np.diag(gram), np.finfo(float).tiny))
    eigenvalues = np.linalg.eigvalsh(gram / np.outer(D, D))
    largest = max(eigenvalues[-1], np.finfo(float).tiny)
    smallest = max(eigenvalues[0], np.finfo(float).eps * largest)
    return float(np.sqrt(largest / smallest))


def get_bretthorst_evidence(t, d, N, signals, transients, domain, max_condition):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    N : int
        Effective number of samples.
    signals : np.ndarray
        Signals (f, Q) at the MAP, shape (s, 2); may be empty.
    transients : transients
        Filter transients on t.
    domain : domain
        Subband ranges; the prior box is [f_fit_min, f_fit_max] x
        [Q_min, Q_max].
    max_condition : float
        Basis condition number above which the model is invalid.

    Returns
    -------
    float
        Log global likelihood up to a model-independent constant; -inf
        for an invalid model.

    Notes
    -----
    TODO
    """
    s = signals.shape[0]
    m = 2 * s
    log_2 = np.log(2.0)
    log_log_R_sigma = np.log(np.log(BRETTHORST_RATIO_SIGMA))
    d_perp = d - transients.basis @ (transients.basis.T @ d)
    sum_sq = float(d_perp @ d_perp)
    if s == 0:
        return float(
            gammaln(N / 2) - log_2 - log_log_R_sigma - (N / 2) * np.log(sum_sq / 2)
        )

    f, Q = signals[:, 0], signals[:, 1]
    inside = np.all(
        (f >= domain.f_fit_min)
        & (f <= domain.f_fit_max)
        & (Q >= domain.Q_min)
        & (Q <= domain.Q_max)
    )
    if N <= m + 2 or not inside or get_condition_number(t, signals) > max_condition:
        return -np.inf
    r = np.asarray(get_projection_pieces(t, d, signals, transients)[2])
    rss = float(r @ r)
    projected = sum_sq - rss
    if rss <= 0 or projected <= 0:
        return -np.inf

    half_widths = [
        0.5 * (domain.f_fit_max - domain.f_fit_min),
        0.5 * np.log(domain.Q_max / domain.Q_min),
    ]
    jacobian = np.tile(half_widths, s)
    fisher_x = get_fisher_precision(t, d, N, signals, transients)
    fisher_x = fisher_x * np.outer(jacobian, jacobian) * rss / (N - m)
    eigenvalues = np.linalg.eigvalsh(fisher_x)
    determined = eigenvalues > 0.5 * np.pi * rss / (N - m)
    dof = N - m - int(np.sum(determined))
    if dof <= 0:
        return -np.inf

    amplitude_term = (
        gammaln(m / 2)
        - log_2
        - np.log(np.log(BRETTHORST_RATIO_DELTA))
        - (m / 2) * np.log(projected / 2)
    )
    location_term = np.sum(
        -log_2 + 0.5 * np.log(2 * np.pi) - 0.5 * np.log(eigenvalues[determined])
    )
    label_term = gammaln(s + 1)
    noise_term = (
        gammaln(dof / 2) - log_2 - log_log_R_sigma - (dof / 2) * np.log(rss / 2)
    )
    return float(amplitude_term + location_term + label_term + noise_term)


def sort_signals(signals):
    """
    Parameters
    ----------
    signals : np.ndarray
        Signals (f, Q), shape (s, 2).

    Returns
    -------
    np.ndarray
        The same signals in order of increasing frequency.

    Notes
    -----
    TODO
    """
    return signals[np.argsort(signals[:, 0])]


def get_probability_surface(
    t, d, N, transients, f_min, f_max, Q_min, Q_max, f_points, Q_points, signals
):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    N : int
        Effective number of samples.
    transients : transients
        Filter transients on t.
    f_min, f_max : float
        Frequency range of the grid (Hz).
    Q_min, Q_max : float
        Quality-factor range of the grid.
    f_points, Q_points : int
        Grid size (f, Q); f linear, Q logarithmic.
    signals : np.ndarray
        Existing signals (f, Q), shape (s, 2); may be empty.

    Returns
    -------
    f_space : np.ndarray
        Grid frequencies (Hz), shape (f_points,).
    Q_space : np.ndarray
        Grid quality factors, shape (Q_points,).
    log_prob_space : np.ndarray
        Log probability of one new signal at each grid point given the
        existing signals, shape (f_points, Q_points).

    Notes
    -----
    TODO
    """
    r = get_residual(t, d, signals, transients)
    f_space = np.linspace(f_min, f_max, f_points)
    Q_margin = 1e-6 * (Q_max - Q_min)
    Q_space = np.geomspace(Q_min + Q_margin, Q_max - Q_margin, Q_points)

    sum_sq = float(r @ r)
    floor = np.finfo(float).eps * sum_sq
    step = f_space[1] - f_space[0] if f_points > 1 else 0.0
    width = int(np.ceil(np.sqrt(f_points)))
    blocks = int(np.ceil(f_points / width))

    fixed = None
    if signals.shape[0] > 0:
        z_fixed = get_rates(signals)
        s, K = z_fixed.shape[0], transients.basis.shape[1]
        overlap_fixed = get_transient_overlap(t, z_fixed, transients)
        M = np.eye(2 * s + K)
        M[: 2 * s, : 2 * s] = get_gram(t, z_fixed)
        M[: 2 * s, 2 * s :] = overlap_fixed
        M[2 * s :, : 2 * s] = overlap_fixed.T
        L_fixed, D_fixed = get_equilibrated_cholesky(0.5 * (M + M.T))
        fixed = (z_fixed, L_fixed, D_fixed)

    log_prob_space = np.empty((f_points, Q_points))
    for k, Q in enumerate(Q_space):
        rate = 2 * np.pi * (1j - 1 / (2 * Q))
        giant = (
            np.exp(np.outer(rate * (f_space[0] + np.arange(blocks) * width * step), t))
            * r
        )
        baby = np.exp(np.outer(rate * np.arange(width) * step, t))
        sums = (giant @ baby.T).ravel()[:f_points]
        z = rate * f_space
        zero = np.zeros(f_points)
        A = get_geometric_sums(t, z, zero, z, zero)
        C = get_geometric_sums(t, z, zero, np.conj(z), zero)
        cc, cs, ss = 0.5 * np.real(A + C), 0.5 * np.imag(A - C), 0.5 * np.real(C - A)
        overlap = get_transient_overlap(t, z, transients)
        if fixed is not None:
            z_fixed, L_fixed, D_fixed = fixed
            rows = np.vstack((get_cross_gram(t, z_fixed, z), overlap.T))
            Y = solve_triangular(
                L_fixed, rows / D_fixed[:, None], lower=True, check_finite=False
            )
            Y_c, Y_s = Y[:, :f_points], Y[:, f_points:]
            cc = cc - np.sum(Y_c**2, axis=0)
            cs = cs - np.sum(Y_c * Y_s, axis=0)
            ss = ss - np.sum(Y_s**2, axis=0)
        else:
            overlap_c, overlap_s = overlap[:f_points], overlap[f_points:]
            cc = cc - np.sum(overlap_c**2, axis=1)
            cs = cs - np.sum(overlap_c * overlap_s, axis=1)
            ss = ss - np.sum(overlap_s**2, axis=1)
        bc, bs = sums.real, sums.imag
        determinant = cc * ss - cs**2
        positive = determinant > 0
        projection = np.where(
            positive,
            (ss * bc**2 - 2 * cs * bc * bs + cc * bs**2)
            / np.where(positive, determinant, 1.0),
            0.0,
        )
        rss = np.maximum(sum_sq - projection, floor)
        log_prob_space[:, k] = 0.5 * (2 - N) * np.log(rss / sum_sq)

    return f_space, Q_space, log_prob_space


def get_coupling(precision):
    """
    Parameters
    ----------
    precision : np.ndarray
        Precision of (f, log Q), shape (2 s, 2 s), interleaved [f_1, log
        Q_1, f_2, log Q_2, ...].

    Returns
    -------
    np.ndarray
        Frobenius norm of each signal pair's 2 x 2 correlation block,
        shape (s, s), diagonal 0.

    Notes
    -----
    TODO
    """
    s = precision.shape[0] // 2
    if s == 0:
        return np.zeros((0, 0))
    scale = np.sqrt(np.maximum(np.diag(precision), np.finfo(float).tiny))
    eigenvalues, eigenvectors = np.linalg.eigh(precision / np.outer(scale, scale))
    floor = np.finfo(float).eps * max(eigenvalues[-1], np.finfo(float).tiny)
    covariance = (eigenvectors / np.maximum(eigenvalues, floor)) @ eigenvectors.T
    std = np.sqrt(np.maximum(np.diag(covariance), np.finfo(float).tiny))
    correlation = covariance / np.outer(std, std)
    coupling = np.sqrt(np.sum(correlation.reshape(s, 2, s, 2) ** 2, axis=(1, 3)))
    np.fill_diagonal(coupling, 0.0)
    return coupling


def get_blocks(coupling, coupling_condition, max_block):
    """
    Parameters
    ----------
    coupling : np.ndarray
        Signal coupling, shape (s, s).
    coupling_condition : float
        Coupling above which two signals are linked.
    max_block : int or None
        Largest block; None is unlimited.

    Returns
    -------
    list of list of int
        Signal indices of each block, every signal in exactly one block
        (singletons included), largest blocks first.

    Notes
    -----
    TODO
    """
    s = coupling.shape[0]
    max_block = s if max_block is None else max_block
    parent = list(range(s))
    size = [1] * s

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rows, cols = np.triu_indices(s, k=1)
    strength = coupling[rows, cols]
    linked = strength > coupling_condition
    order = np.argsort(-strength[linked], kind="stable")
    for i, j in zip(rows[linked][order], cols[linked][order]):
        root_i, root_j = find(int(i)), find(int(j))
        if root_i != root_j and size[root_i] + size[root_j] <= max_block:
            parent[root_j] = root_i
            size[root_i] += size[root_j]

    groups = {}
    for i in range(s):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda group: (-len(group), group[0]))


def get_block_problem(t, d, N, transients, domain, signals, block):
    """
    Parameters
    ----------
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    N : int
        Effective number of samples.
    transients : transients
        Filter transients on t.
    domain : domain
        Subband ranges; the prior box is [f_fit_min, f_fit_max] x
        [Q_min, Q_max].
    signals : jax.Array
        All signals (f, Q), shape (s, 2).
    block : jax.Array
        Indices of the block's signals, shape (b,), integer; the others
        are held fixed.

    Returns
    -------
    problem : block_problem
        Constants of the block's conditional posterior.
    x0 : jax.Array
        The block's starting point [f_B..., log Q_B...], shape (2 b,),
        kept BOX_INTERIOR inside the prior box.

    Notes
    -----
    TODO
    """
    s, b = signals.shape[0], block.shape[0]
    n_fixed = s - b
    padded = BLOCK_PAD * -(-n_fixed // BLOCK_PAD)
    K = transients.basis.shape[1]
    fixed_signals = signals[jnp.setdiff1d(jnp.arange(s), block, size=n_fixed)]

    r_fixed = get_projection_pieces(t, d, fixed_signals, transients)[2]
    d_perp = d - transients.basis @ (transients.basis.T @ d)
    z_real = get_rates(fixed_signals, xp=jnp)
    z_fixed = jnp.concatenate((z_real, jnp.full(padded - n_fixed, -1.0 + 0j)))
    fixed_mask = jnp.concatenate((jnp.ones(n_fixed), jnp.zeros(padded - n_fixed)))

    real = np.concatenate((np.arange(n_fixed), padded + np.arange(n_fixed)))
    transient_columns = 2 * padded + np.arange(K)
    overlap = get_transient_overlap(t, z_real, transients, xp=jnp)
    gram = jnp.eye(2 * padded + K)
    gram = gram.at[np.ix_(real, real)].set(get_gram(t, z_real, xp=jnp))
    gram = gram.at[np.ix_(real, transient_columns)].set(overlap)
    gram = gram.at[np.ix_(transient_columns, real)].set(overlap.T)
    fixed_cholesky, fixed_scale = get_equilibrated_cholesky(
        0.5 * (gram + gram.T), xp=jnp
    )

    lower = jnp.repeat(jnp.array([domain.f_fit_min, jnp.log(domain.Q_min)]), b)
    width = jnp.repeat(
        jnp.array(
            [domain.f_fit_max - domain.f_fit_min, jnp.log(domain.Q_max / domain.Q_min)]
        ),
        b,
    )
    x0 = jnp.concatenate((signals[block, 0], jnp.log(signals[block, 1])))
    x0 = jnp.clip(x0, lower + BOX_INTERIOR * width, lower + (1 - BOX_INTERIOR) * width)

    problem = block_problem(
        t=t,
        r_fixed=r_fixed,
        rss_fixed=r_fixed @ r_fixed,
        sum_sq=d_perp @ d_perp,
        half_m_minus_N=0.5 * (2 * s - N),
        z_fixed=z_fixed,
        fixed_mask=fixed_mask,
        fixed_cholesky=fixed_cholesky,
        fixed_scale=fixed_scale,
        transients=transients,
        lower=lower,
        width=width,
    )
    return problem, x0


@jax.jit
def get_block_log_prob(x, problem):
    """
    Parameters
    ----------
    x : jax.Array
        The block's [f_B..., log Q_B...], shape (2 b,).
    problem : block_problem
        Constants of the block's conditional posterior.

    Returns
    -------
    jax.Array
        get_log_prob of all signals with the block at x and the others
        fixed, scalar.

    Notes
    -----
    TODO
    """
    b = x.shape[0] // 2
    t = problem.t
    z = get_rates(jnp.stack((x[:b], jnp.exp(x[b:])), axis=-1), xp=jnp)
    Er = jnp.exp(z[:, None] * t[None, :]) @ problem.r_fixed
    h = jnp.concatenate((Er.real, Er.imag))
    mask = jnp.concatenate((problem.fixed_mask, problem.fixed_mask))
    overlap = jnp.concatenate(
        (
            get_cross_gram(t, z, problem.z_fixed, xp=jnp) * mask[None, :],
            get_transient_overlap(t, z, problem.transients, xp=jnp),
        ),
        axis=1,
    )
    W = jax.scipy.linalg.solve_triangular(
        problem.fixed_cholesky, (overlap / problem.fixed_scale).T, lower=True
    )
    gram = get_gram(t, z, xp=jnp) - W.T @ W
    L, D = get_equilibrated_cholesky(0.5 * (gram + gram.T), xp=jnp)
    rss = problem.rss_fixed - h @ (jax.scipy.linalg.cho_solve((L, True), h / D) / D)
    rss = jnp.maximum(rss, jnp.finfo(float).eps * problem.sum_sq)
    return problem.half_m_minus_N * jnp.log(rss / problem.sum_sq)


def get_block_potential(problem):
    """
    Parameters
    ----------
    problem : block_problem
        Constants of the block's conditional posterior.

    Returns
    -------
    callable
        Potential energy of the block as a function of its unconstrained
        coordinates u, shape (2 b,), with x = lower + width sigmoid(u).

    Notes
    -----
    TODO
    """

    def potential(u):
        x = problem.lower + problem.width * jax.nn.sigmoid(u)
        log_jacobian = jnp.sum(
            jnp.log(problem.width) - jax.nn.softplus(u) - jax.nn.softplus(-u)
        )
        return -(get_block_log_prob(x, problem) + log_jacobian)

    return potential


def get_block_inverse_mass(precision, block, x0, problem):
    """
    Parameters
    ----------
    precision : np.ndarray
        Precision of (f, log Q) of all signals, shape (2 s, 2 s),
        interleaved [f_1, log Q_1, ...].
    block : np.ndarray
        Indices of the block's signals, shape (b,).
    x0 : np.ndarray
        The block's [f_B..., log Q_B...] at which u is linearized, shape
        (2 b,).
    problem : block_problem
        Constants of the block's conditional posterior.

    Returns
    -------
    np.ndarray
        Dense inverse mass matrix in u, shape (2 b, 2 b).

    Notes
    -----
    TODO
    """
    ridge = 3.0 / np.pi**2
    lower, width = np.asarray(problem.lower), np.asarray(problem.width)
    order = np.concatenate((2 * block, 2 * block + 1))
    q = (np.asarray(x0) - lower) / width
    jacobian = width * q * (1 - q)
    precision_u = precision[np.ix_(order, order)] * np.outer(jacobian, jacobian)
    precision_u = precision_u + ridge * np.eye(order.size)
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (precision_u + precision_u.T))
    inverse_mass = (eigenvectors / np.maximum(eigenvalues, ridge)) @ eigenvectors.T
    return 0.5 * (inverse_mass + inverse_mass.T)


@partial(jax.jit, static_argnames=("warmup", "draws"))
def run_block_chains(keys, u0, inverse_mass, problem, warmup, draws):
    """
    Parameters
    ----------
    keys : jax.Array
        PRNG keys, one per chain, shape (chains, 2).
    u0 : jax.Array
        Unconstrained starting points, shape (chains, 2 b).
    inverse_mass : jax.Array
        Dense inverse mass matrix in u, shape (2 b, 2 b).
    problem : block_problem
        Constants of the block's conditional posterior.
    warmup : int
        Warmup iterations (step size adaptation only).
    draws : int
        Post-warmup draws per chain.

    Returns
    -------
    u : jax.Array
        Draws in u, shape (chains, draws, 2 b).
    potential : jax.Array
        Potential energy of each draw, shape (chains, draws).
    diverging : jax.Array
        Divergence flag of each draw, shape (chains, draws).
    step_size : jax.Array
        Step size after warmup, shape (chains,).

    Notes
    -----
    TODO
    """

    def chain(key, u):
        init_kernel, sample_kernel = hmc(
            potential_fn_gen=get_block_potential, algo="NUTS"
        )
        state = init_kernel(
            u,
            warmup,
            step_size=BLOCK_STEP_SIZE,
            inverse_mass_matrix=inverse_mass,
            adapt_step_size=warmup > 0,
            adapt_mass_matrix=False,
            dense_mass=True,
            max_tree_depth=MAX_TREE_DEPTH,
            model_args=(problem,),
            rng_key=key,
        )

        def step(state, _):
            state = sample_kernel(state, model_args=(problem,))
            return state, (state.z, state.potential_energy, state.diverging)

        state, trace = jax.lax.scan(step, state, None, length=warmup + draws)
        trace = jax.tree_util.tree_map(lambda leaf: leaf[warmup:], trace)
        return (*trace, state.adapt_state.step_size)

    return jax.vmap(chain)(keys, u0)


def sample_blocks(subband_task, signals, blocks, warmup, draws, chains, seed):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband; uses t, d, N, transients, domain and
        subband_hyper.max_condition.
    signals : np.ndarray
        All signals (f, Q), shape (s, 2).
    blocks : list of list of int
        Signal indices of each block, largest first.
    warmup : int
        Warmup iterations per block (step size adaptation only).
    draws : int
        Post-warmup draws per chain.
    chains : int
        Chains per block.
    seed : np.random.SeedSequence
        Seed; one stream per block.

    Returns
    -------
    np.ndarray
        Signals (f, Q), shape (s, 2), each block moved to its best valid
        draw (or kept if no valid draw beats its start).

    Notes
    -----
    TODO
    """
    t, d, N = subband_task.t, subband_task.d, subband_task.N
    transients, domain = subband_task.transients, subband_task.domain
    max_condition = subband_task.subband_hyper.max_condition
    precision = get_fisher_precision(t, d, N, signals, transients)
    signals = np.array(signals, dtype=float)

    def sample(item, device):
        block, block_seed = item
        block = np.asarray(block)
        b = block.size
        problem, x0 = get_block_problem(t, d, N, transients, domain, signals, block)
        lower, width, x0 = (np.asarray(x) for x in (problem.lower, problem.width, x0))
        inverse_mass = get_block_inverse_mass(precision, block, x0, problem)

        u0 = np.log(x0 - lower) - np.log(lower + width - x0)
        key = jax.random.PRNGKey(int(block_seed.generate_state(1)[0]))
        keys = jax.random.split(jax.random.split(key)[1], chains)
        inputs = (keys, np.broadcast_to(u0, (chains, 2 * b)), inverse_mass, problem)
        u, potential, diverging, _ = jax.device_get(
            run_block_chains(*jax.device_put(inputs, device), warmup, draws)
        )

        u = u.reshape(-1, 2 * b)
        potential = potential.reshape(-1)
        log_jacobian = np.sum(
            np.log(width) - np.logaddexp(0, u) - np.logaddexp(0, -u), axis=1
        )
        valid = ~diverging.reshape(-1) & np.isfinite(potential)
        log_probs = np.where(valid, -potential - log_jacobian, -np.inf)
        start = float(get_block_log_prob(x0, problem))
        for index in np.argsort(-log_probs):
            if not log_probs[index] > start:
                break
            x = lower + width / (1 + np.exp(-u[index]))
            trial = signals.copy()
            trial[block, 0], trial[block, 1] = x[:b], np.exp(x[b:])
            if get_condition_number(t, trial) <= max_condition:
                return x
        return x0

    items = list(zip(blocks, seed.spawn(len(blocks))))
    for block, x in zip(blocks, run_threads(sample, items)):
        b = len(block)
        signals[block, 0], signals[block, 1] = x[:b], np.exp(x[b:])
    return signals


@jax.jit
def get_map_residual(p, lower, width, t, d, transients):
    """
    Parameters
    ----------
    p : jax.Array
        Box coordinates [f_1, ..., f_s, log Q_1, ..., log Q_s] scaled to
        [0, 1], shape (2 s,).
    lower : np.ndarray
        Lower box edges of [f..., log Q...], shape (2 s,).
    width : np.ndarray
        Box widths of [f..., log Q...], shape (2 s,).
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    transients : transients
        Filter transients on t.

    Returns
    -------
    jax.Array
        d minus the least-squares fit of the signals and transients,
        shape (n,).

    Notes
    -----
    TODO
    """
    s = p.shape[0] // 2
    x = lower + width * p
    signals = jnp.stack((x[:s], jnp.exp(x[s:])), axis=-1)
    return get_projection_pieces(t, d, signals, transients)[2]


@jax.jit
def get_map_jacobian(p, lower, width, t, d, transients):
    """
    Parameters
    ----------
    p : jax.Array
        Box coordinates [f_1, ..., f_s, log Q_1, ..., log Q_s] scaled to
        [0, 1], shape (2 s,).
    lower : np.ndarray
        Lower box edges of [f..., log Q...], shape (2 s,).
    width : np.ndarray
        Box widths of [f..., log Q...], shape (2 s,).
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    transients : transients
        Filter transients on t.

    Returns
    -------
    jax.Array
        Jacobian of get_map_residual with respect to p, shape (n, 2 s).

    Notes
    -----
    TODO
    """

    def residual(q):
        return get_map_residual(q, lower, width, t, d, transients)

    tangents = jnp.eye(p.shape[0])
    columns = jax.lax.map(lambda v: jax.jvp(residual, (p,), (v,))[1], tangents)
    return columns.T


def map_refine(subband_task, signals):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband; uses t, d, N, transients and domain.
    signals : np.ndarray
        Starting signals (f, Q), shape (s, 2), s >= 1.

    Returns
    -------
    np.ndarray
        Refined signals (f, Q), shape (s, 2), in the input order.

    Notes
    -----
    TODO
    """
    t, d, N = subband_task.t, subband_task.d, subband_task.N
    transients, domain = subband_task.transients, subband_task.domain
    s = signals.shape[0]
    lower = np.repeat([domain.f_fit_min, np.log(domain.Q_min)], s)
    width = np.repeat(
        [domain.f_fit_max - domain.f_fit_min, np.log(domain.Q_max / domain.Q_min)], s
    )
    x0 = np.concatenate((signals[:, 0], np.log(signals[:, 1])))
    p0 = np.clip((x0 - lower) / width, MAP_BOUND_TOLERANCE, 1 - MAP_BOUND_TOLERANCE)
    arguments = (lower, width, t, d, transients)

    def to_signals(p):
        x = lower + width * p
        return jnp.stack((x[:s], jnp.exp(x[s:])), axis=-1)

    rss = float(jnp.sum(get_map_residual(p0, *arguments) ** 2))
    scale = np.sqrt(max(N - 2 * s, 1) / max(rss, np.finfo(float).tiny))

    def get_cost_residual(p):
        value = np.asarray(get_map_residual(p, *arguments)) * scale
        return value if np.all(np.isfinite(value)) else np.full_like(value, 1e150)

    def get_cost_jacobian(p):
        return np.asarray(get_map_jacobian(p, *arguments)) * scale

    start = float(get_log_prob(t, d, N, to_signals(p0), transients))
    try:
        result = least_squares(
            get_cost_residual,
            p0,
            jac=get_cost_jacobian,
            bounds=(0.0, 1.0),
            method="trf",
            x_scale="jac",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-10,
            max_nfev=MAP_MAX_EVALUATIONS,
        )
    except ValueError:
        return np.asarray(to_signals(p0))
    p = np.clip(result.x, BOX_INTERIOR, 1 - BOX_INTERIOR)
    final = float(get_log_prob(t, d, N, to_signals(p), transients))
    return np.asarray(to_signals(p if final >= start else p0))


def refine(subband_task, signals, seed):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband; uses t, d, N, transients, domain and
        subband_hyper.
    signals : np.ndarray
        Current signals (f, Q), shape (s, 2), s >= 1.
    seed : np.random.SeedSequence
        Seed; one stream per branch.

    Returns
    -------
    np.ndarray
        Refined signals (f, Q), shape (s, 2).

    Notes
    -----
    TODO
    """
    t, d, N = subband_task.t, subband_task.d, subband_task.N
    transients, hyper = subband_task.transients, subband_task.subband_hyper
    seed_nuts_first, seed_map_first = seed.spawn(2)

    def is_valid(x):
        return get_condition_number(t, x) <= hyper.max_condition

    def sample_then_map(start, branch_seed):
        precision = get_fisher_precision(t, d, N, start, transients)
        blocks = get_blocks(
            get_coupling(precision), hyper.coupling_condition, hyper.max_block
        )
        sampled = sample_blocks(
            subband_task,
            start,
            blocks,
            hyper.block_warmup,
            hyper.draws,
            hyper.chains,
            branch_seed,
        )
        return map_refine(subband_task, sampled)

    parallel = len(get_available_cpus()) >= 2
    with ThreadPoolExecutor(max_workers=1) as executor:
        if parallel:
            future = executor.submit(sample_then_map, signals, seed_nuts_first)
        map_start = map_refine(subband_task, signals)
        map_first = sample_then_map(map_start, seed_map_first)
        if parallel:
            nuts_first = future.result()
        else:
            nuts_first = sample_then_map(signals, seed_nuts_first)

    candidates = []
    for result in (nuts_first, map_first):
        if not is_valid(result) and is_valid(signals) and is_valid(map_start):
            result = map_start
        log_prob = float(get_log_prob(t, d, N, jnp.asarray(result), transients))
        candidates.append((is_valid(result), log_prob, result))
    return max(candidates, key=lambda candidate: candidate[:2])[2]


def run_greedy(subband_task, seed):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband.
    seed : np.random.SeedSequence
        Seed; one stream per refinement.

    Returns
    -------
    list of checkpoint
        One checkpoint per signal count, from 0 signals up; entry k has
        k signals. Unscored counts have score None; a count over
        max_condition has score -inf and ends the list.

    Notes
    -----
    TODO
    """
    t, d, N = subband_task.t, subband_task.d, subband_task.N
    transients, domain = subband_task.transients, subband_task.domain
    hyper = subband_task.subband_hyper
    f_margin = 1e-6 * (domain.f_fit_max - domain.f_fit_min)

    signals = np.empty((0, 2))
    score = get_bretthorst_evidence(
        t, d, N, signals, transients, domain, hyper.max_condition
    )
    checkpoints = [checkpoint(signals=signals, score=score, refined=False)]
    previous = score

    while hyper.depth is None or signals.shape[0] < hyper.depth:
        f_space, Q_space, log_prob_space = get_probability_surface(
            t,
            d,
            N,
            transients,
            domain.f_fit_min + f_margin,
            domain.f_fit_max - f_margin,
            domain.Q_min,
            domain.Q_max,
            hyper.f_points,
            hyper.Q_points,
            signals,
        )
        f_index, Q_index = np.unravel_index(
            np.argmax(log_prob_space), log_prob_space.shape
        )
        signals = np.vstack((signals, [f_space[f_index], Q_space[Q_index]]))

        refined = signals.shape[0] % hyper.signal_step == 0
        if refined:
            signals = refine(subband_task, signals, seed.spawn(1)[0])

        if get_condition_number(t, signals) > hyper.max_condition:
            checkpoints.append(
                checkpoint(signals=signals, score=-np.inf, refined=refined)
            )
            break

        score = None
        if refined:
            score = get_bretthorst_evidence(
                t, d, N, signals, transients, domain, hyper.max_condition
            )
        checkpoints.append(checkpoint(signals=signals, score=score, refined=refined))
        if refined:
            if score < previous:
                break
            previous = score

    return checkpoints


def bisect(subband_task, checkpoints, seed):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband.
    checkpoints : list of checkpoint
        Checkpoints from run_greedy, entry k with k signals; refined and
        scored in place.
    seed : np.random.SeedSequence
        Seed; one stream per refinement.

    Returns
    -------
    checkpoint
        The checkpoint with the highest score.

    Notes
    -----
    TODO
    """
    t, d, N = subband_task.t, subband_task.d, subband_task.N
    transients, domain = subband_task.transients, subband_task.domain
    max_condition = subband_task.subband_hyper.max_condition

    def measure(count):
        entry = checkpoints[count]
        entry.signals = refine(subband_task, entry.signals, seed.spawn(1)[0])
        entry.refined = True
        entry.score = get_bretthorst_evidence(
            t, d, N, entry.signals, transients, domain, max_condition
        )

    last = len(checkpoints) - 1
    if checkpoints[last].score is None:
        measure(last)

    while True:
        measured = [
            count
            for count, entry in enumerate(checkpoints)
            if entry.score is not None and np.isfinite(entry.score)
        ]
        best = max(measured, key=lambda count: checkpoints[count].score)
        left = max([count for count in measured if count < best], default=0)
        right = min([count for count in measured if count > best], default=last)
        candidates = sorted(
            {
                count
                for count in ((left + best) // 2, (best + right) // 2)
                if checkpoints[count].score is None
            }
        )
        if not candidates:
            return checkpoints[best]
        for count in candidates:
            measure(count)


@jax.jit
def run_gibbs_transitions(
    keys, signals, step_size, block, inverse_mass, t, d, N, transients, domain
):
    """
    Parameters
    ----------
    keys : jax.Array
        PRNG keys, one per chain, shape (chains, 2).
    signals : jax.Array
        Current signals (f, Q) of each chain, shape (chains, s, 2).
    step_size : jax.Array
        The block's step size in each chain, shape (chains,).
    block : jax.Array
        Indices of the block's signals, shape (b,), integer.
    inverse_mass : jax.Array
        The block's dense inverse mass matrix in u, shape (2 b, 2 b).
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    N : int
        Effective number of samples.
    transients : transients
        Filter transients on t.
    domain : domain
        Subband ranges (prior box).

    Returns
    -------
    signals : jax.Array
        Signals after one NUTS transition of the block in each chain,
        shape (chains, s, 2).
    accept_prob : jax.Array
        Acceptance probability of each transition, shape (chains,).
    num_steps : jax.Array
        Leapfrog steps of each transition, shape (chains,).
    diverging : jax.Array
        Divergence flag of each transition, shape (chains,).

    Notes
    -----
    TODO
    """
    b = block.shape[0]

    def transition(key, signals, step_size):
        problem, x = get_block_problem(t, d, N, transients, domain, signals, block)
        u = jnp.log(x - problem.lower) - jnp.log(problem.lower + problem.width - x)
        init_kernel, sample_kernel = hmc(
            potential_fn_gen=get_block_potential, algo="NUTS"
        )
        state = init_kernel(
            u,
            0,
            step_size=step_size,
            inverse_mass_matrix=inverse_mass,
            adapt_step_size=False,
            adapt_mass_matrix=False,
            dense_mass=True,
            max_tree_depth=MAX_TREE_DEPTH,
            model_args=(problem,),
            rng_key=key,
        )
        state = sample_kernel(state, model_args=(problem,))
        x = problem.lower + problem.width * jax.nn.sigmoid(state.z)
        signals = signals.at[block, 0].set(x[:b]).at[block, 1].set(jnp.exp(x[b:]))
        return signals, state.accept_prob, state.num_steps, state.diverging

    return jax.vmap(transition)(keys, signals, step_size)


def sample_posterior(subband_task, signals, seed):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband; uses t, d, N, transients, domain and
        subband_hyper (coupling_condition, max_block, final_warmup,
        draws, chains).
    signals : np.ndarray
        Signals (f, Q) at the selected MAP, shape (s, 2), s >= 1.
    seed : np.random.SeedSequence
        Seed.

    Returns
    -------
    dict
        signals : np.ndarray
            Draws of (f, Q), shape (chains, draws, s, 2), each draw
            sorted by f.
        blocks : list of np.ndarray
            Signal indices of each block, in the f-sorted order of the
            MAP.
        step_size : np.ndarray
            Step size of each block and chain, shape (B, chains).
        accept_prob, num_steps, diverging : np.ndarray
            Per transition, shape (chains, draws, B).

    Notes
    -----
    TODO
    """
    t, d, N = subband_task.t, subband_task.d, subband_task.N
    transients, domain = subband_task.transients, subband_task.domain
    hyper = subband_task.subband_hyper
    chains = hyper.chains
    signals = sort_signals(np.asarray(signals, dtype=float))
    precision = get_fisher_precision(t, d, N, signals, transients)
    blocks = get_blocks(
        get_coupling(precision), hyper.coupling_condition, hyper.max_block
    )
    blocks = [np.asarray(block) for block in blocks]
    warmup_seed, sweep_seed = seed.spawn(2)

    def warm_up(item, device):
        block, block_seed = item
        problem, x0 = get_block_problem(t, d, N, transients, domain, signals, block)
        lower, width, x0 = (np.asarray(x) for x in (problem.lower, problem.width, x0))
        inverse_mass = get_block_inverse_mass(precision, block, x0, problem)
        u0 = np.log(x0 - lower) - np.log(lower + width - x0)
        key = jax.random.PRNGKey(int(block_seed.generate_state(1)[0]))
        keys = jax.random.split(key, chains)
        inputs = (keys, np.broadcast_to(u0, (chains, u0.size)), inverse_mass, problem)
        outputs = run_block_chains(
            *jax.device_put(inputs, device), hyper.final_warmup, 0
        )
        return inverse_mass, np.asarray(outputs[3])

    items = list(zip(blocks, warmup_seed.spawn(len(blocks))))
    inverse_masses, step_sizes = zip(*run_threads(warm_up, items))

    key = jax.random.PRNGKey(int(sweep_seed.generate_state(1)[0]))
    current = jnp.broadcast_to(jnp.asarray(signals), (chains,) + signals.shape)
    draws, accept_prob, num_steps, diverging = [], [], [], []
    for _ in range(hyper.draws):
        sweep = []
        for block, inverse_mass, step_size in zip(blocks, inverse_masses, step_sizes):
            key, subkey = jax.random.split(key)
            current, *statistics = run_gibbs_transitions(
                jax.random.split(subkey, chains),
                current,
                step_size,
                block,
                inverse_mass,
                t,
                d,
                N,
                transients,
                domain,
            )
            sweep.append(statistics)
        draws.append(current)
        accept_prob.append(jnp.stack([s[0] for s in sweep], axis=-1))
        num_steps.append(jnp.stack([s[1] for s in sweep], axis=-1))
        diverging.append(jnp.stack([s[2] for s in sweep], axis=-1))

    draws = np.asarray(jnp.stack(draws, axis=1))
    order = np.argsort(draws[..., 0], axis=-1)
    return {
        "signals": np.take_along_axis(draws, order[..., None], axis=2),
        "blocks": blocks,
        "step_size": np.stack(step_sizes),
        "accept_prob": np.asarray(jnp.stack(accept_prob, axis=1)),
        "num_steps": np.asarray(jnp.stack(num_steps, axis=1)),
        "diverging": np.asarray(jnp.stack(diverging, axis=1)),
    }


@jax.jit
def get_amplitude_draws(signals, normal, chi_square, t, d, transients):
    """
    Parameters
    ----------
    signals : jax.Array
        (f, Q) draws, shape (n_draws, s, 2).
    normal : jax.Array
        Standard normal variates, shape (n_draws, 2 s).
    chi_square : jax.Array
        Chi-square variates with N - 2 s degrees of freedom, shape
        (n_draws,).
    t : np.ndarray
        Uniform sample times (s), shape (n,).
    d : np.ndarray
        Data, shape (n,).
    transients : transients
        Filter transients on t.

    Returns
    -------
    beta : jax.Array
        Amplitude draws [beta_cos..., beta_sin...] of the filtered
        signals, shape (n_draws, 2 s).
    noise_variance : jax.Array
        Noise variance draws, shape (n_draws,).

    Notes
    -----
    TODO
    """

    def draw(inputs):
        x, z, chi_square = inputs
        _, c, r, L, D = get_projection_pieces(t, d, x, transients)
        noise_variance = (r @ r) / chi_square
        deviation = jax.scipy.linalg.solve_triangular(L.T, z, lower=False) / D
        beta = jnp.concatenate((c.real, -c.imag))
        return beta + jnp.sqrt(noise_variance) * deviation, noise_variance

    return jax.lax.map(draw, (signals, normal, chi_square))


def get_amplitudes(subband_task, draws, seed):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband; uses t, d, N, transients and subband_filter.
    draws : dict
        Output of sample_posterior; uses signals, shape (chains, draws,
        s, 2).
    seed : np.random.SeedSequence
        Seed.

    Returns
    -------
    dict
        A : np.ndarray
            Amplitude draws of the unfiltered signals, shape (chains,
            draws, s).
        phi : np.ndarray
            Phase draws (rad) of the unfiltered signals, in (-pi, pi],
            shape (chains, draws, s).
        noise_variance : np.ndarray
            Noise variance draws, shape (chains, draws).

    Notes
    -----
    TODO
    """
    t, d, N = subband_task.t, subband_task.d, subband_task.N
    sos, fs = subband_task.subband_filter.sos, subband_task.subband_filter.fs
    signals = np.asarray(draws["signals"], dtype=float)
    shape = signals.shape[:3]
    s = shape[2]
    signals = signals.reshape(-1, s, 2)
    rng = np.random.default_rng(seed)
    normal = rng.standard_normal((signals.shape[0], 2 * s))
    chi_square = rng.chisquare(N - 2 * s, signals.shape[0])

    beta, noise_variance = get_amplitude_draws(
        signals, normal, chi_square, t, d, subband_task.transients
    )
    beta = np.asarray(beta)
    filtered = beta[:, s:] + 1j * beta[:, :s]

    def get_response(z):
        w = 1.0 / z[..., None]
        numerator = sos[:, 0] + sos[:, 1] * w + sos[:, 2] * w**2
        denominator = sos[:, 3] + sos[:, 4] * w + sos[:, 5] * w**2
        return np.prod(numerator / denominator, axis=-1)

    z = np.exp(get_rates(signals.reshape(-1, 2)).reshape(-1, s) / fs)
    unfiltered = filtered / (get_response(z) * get_response(1.0 / z))
    return {
        "A": np.abs(unfiltered).reshape(shape),
        "phi": np.angle(unfiltered).reshape(shape),
        "noise_variance": np.asarray(noise_variance).reshape(shape[:2]),
    }


def get_subband_result(
    subband_task, best_checkpoint, checkpoints, draws, amplitude_draws
):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband.
    best_checkpoint : checkpoint
        The selected checkpoint (signals at the MAP).
    checkpoints : list of checkpoint
        All checkpoints, entry k with k signals.
    draws : dict or None
        Output of sample_posterior; None for no signals.
    amplitude_draws : dict or None
        Output of get_amplitudes; None for no signals.

    Returns
    -------
    subband_result
        Posterior means and standard deviations of f, Q, A and phi (phi:
        circular mean and spread), shape (s,) each, sorted by f; VIF per
        signal, SNR, noise variance and basis condition number at the
        MAP; score trajectory, shape (k, 2) of (count, score); sampler
        diagnostics; and the draws if return_draws.

    Notes
    -----
    TODO
    """
    t, d, N = subband_task.t, subband_task.d, subband_task.N
    transients = subband_task.transients
    signals = sort_signals(np.asarray(best_checkpoint.signals, dtype=float))
    s, m = signals.shape[0], 2 * signals.shape[0]
    d_perp = d - transients.basis @ (transients.basis.T @ d)
    sum_sq = float(d_perp @ d_perp)
    trajectory = np.array(
        [
            (count, entry.score)
            for count, entry in enumerate(checkpoints)
            if entry.score is not None
        ]
    )
    if s == 0:
        empty = np.empty(0)
        return subband_result(
            f=empty,
            Q=empty,
            A=empty,
            phi=empty,
            f_std=empty,
            Q_std=empty,
            A_std=empty,
            phi_std=empty,
            VIF=empty,
            SNR=0.0,
            noise_variance=sum_sq / (N - 2),
            condition_number=1.0,
            score_trajectory=trajectory,
            sampler_diagnostics={},
            draws=None,
        )

    pieces = get_projection_pieces(t, d, signals, transients)
    _, _, r, L, D = (np.asarray(x) for x in pieces)
    rss = float(r @ r)
    L_inverse = solve_triangular(L, np.eye(m), lower=True)
    gram_diagonal = np.diag(get_gram(t, get_rates(signals)))
    vif = np.sum(L_inverse**2, axis=0) / D**2 * gram_diagonal
    dof = max(N - m - 2, 1)
    n_free = t.size - transients.basis.shape[1]
    noise = max(N * rss / (n_free * dof), np.finfo(float).eps * sum_sq / dof)
    snr = np.sqrt((m / N) * (1 + (sum_sq - rss) / (m * noise)))

    f, Q = draws["signals"][..., 0], draws["signals"][..., 1]
    A, phi = amplitude_draws["A"], amplitude_draws["phi"]
    phi_centre = np.angle(np.mean(np.exp(1j * phi), axis=(0, 1)))
    phi_deviation = np.angle(np.exp(1j * (phi - phi_centre)))
    diagnostics = {
        "blocks": draws["blocks"],
        "step_size": draws["step_size"],
        "accept_prob": draws["accept_prob"].mean(axis=(0, 1)),
        "num_steps": draws["num_steps"].mean(axis=(0, 1)),
        "divergences": draws["diverging"].sum(axis=(0, 1)),
        "ess": np.stack(
            (effective_sample_size(f), effective_sample_size(np.log(Q))), axis=-1
        ),
        "r_hat": np.stack(
            (split_gelman_rubin(f), split_gelman_rubin(np.log(Q))), axis=-1
        ),
    }
    returned = None
    if subband_task.subband_hyper.return_draws:
        returned = {"signals": draws["signals"], **amplitude_draws}

    return subband_result(
        f=f.mean(axis=(0, 1)),
        Q=Q.mean(axis=(0, 1)),
        A=A.mean(axis=(0, 1)),
        phi=phi_centre,
        f_std=f.std(axis=(0, 1)),
        Q_std=Q.std(axis=(0, 1)),
        A_std=A.std(axis=(0, 1)),
        phi_std=phi_deviation.std(axis=(0, 1)),
        VIF=np.maximum(vif[:s], vif[s:]),
        SNR=float(snr),
        noise_variance=float(amplitude_draws["noise_variance"].mean()),
        condition_number=get_condition_number(t, signals),
        score_trajectory=trajectory,
        sampler_diagnostics=diagnostics,
        draws=returned,
    )


def process_subband(subband_task):
    """
    Parameters
    ----------
    subband_task : subband_task
        Prepared subband.

    Returns
    -------
    subband_result
        Signals, uncertainties and diagnostics of the subband.

    Notes
    -----
    TODO
    """
    greedy_seed, bisect_seed, posterior_seed, amplitude_seed = (
        subband_task.subband_hyper.seed.spawn(4)
    )

    checkpoints = run_greedy(subband_task, greedy_seed)
    best_checkpoint = bisect(subband_task, checkpoints, bisect_seed)
    draws, amplitude_draws = None, None
    if best_checkpoint.signals.shape[0] > 0:
        draws = sample_posterior(subband_task, best_checkpoint.signals, posterior_seed)
        amplitude_draws = get_amplitudes(subband_task, draws, amplitude_seed)

    return get_subband_result(
        subband_task, best_checkpoint, checkpoints, draws, amplitude_draws
    )


def combine_subband_results(subband_tasks, subband_results, t0):
    """
    Parameters
    ----------
    subband_tasks : list of subband_task
        Prepared subbands, in order of increasing frequency.
    subband_results : list of subband_result
        Results of each subband, in the order of subband_tasks.
    t0 : float
        Time of the first sample on the input clock (s).

    Returns
    -------
    results
        The signals each subband keeps in its core [f_core_min,
        f_core_max) (the last core closed above), in order of increasing
        frequency, with their subband index (0-based); SNR and noise
        variance per subband, shape (subbands,); the subband results;
        and t0.

    Notes
    -----
    TODO
    """
    names = ["f", "Q", "A", "phi", "f_std", "Q_std", "A_std", "phi_std", "VIF"]
    kept = {name: [] for name in names + ["subband"]}
    last = len(subband_tasks) - 1
    for index, (task, result) in enumerate(zip(subband_tasks, subband_results)):
        f, domain = np.asarray(result.f), task.domain
        upper = f <= domain.f_core_max if index == last else f < domain.f_core_max
        core = (f >= domain.f_core_min) & upper
        for name in names:
            kept[name].append(np.asarray(getattr(result, name))[core])
        kept["subband"].append(np.full(int(core.sum()), index))

    combined = {name: np.concatenate(values) for name, values in kept.items()}
    return results(
        **combined,
        SNR=np.array([result.SNR for result in subband_results]),
        noise_variance=np.array([result.noise_variance for result in subband_results]),
        subband_results=list(subband_results),
        t0=t0,
    )


def get_available_cpus():
    """
    Returns
    -------
    list of int
        CPUs this process may run on (its affinity mask where
        supported).

    Notes
    -----
    TODO
    """
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def send_object(stream, obj):
    """
    Parameters
    ----------
    stream : binary file object
        Writable stream (a worker pipe).
    obj : object
        Picklable object to send.

    Returns
    -------
    None

    Notes
    -----
    TODO
    """
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(len(data).to_bytes(8, "little"))
    stream.write(data)
    stream.flush()


def receive_object(stream):
    """
    Parameters
    ----------
    stream : binary file object
        Readable stream (a worker pipe).

    Returns
    -------
    object
        The next object sent on the stream.

    Notes
    -----
    TODO
    """
    header = stream.read(8)
    if len(header) < 8:
        raise EOFError
    size = int.from_bytes(header, "little")
    data = stream.read(size)
    if len(data) < size:
        raise EOFError
    return pickle.loads(data)


def get_module_name():
    """
    Returns
    -------
    str
        Importable name of this module, used by workers.

    Notes
    -----
    TODO
    """
    if __name__ != "__main__":
        return __name__
    return os.path.splitext(os.path.basename(os.path.abspath(__file__)))[0]


def start_worker(cpu_slice, chains):
    """
    Parameters
    ----------
    cpu_slice : list of int
        CPUs assigned to the worker.
    chains : int
        Number of NUTS chains per block.

    Returns
    -------
    subprocess.Popen
        The worker process, with pipes on stdin and stdout.

    Notes
    -----
    TODO
    """
    environment = os.environ.copy()
    n_cpus = len(cpu_slice)

    existing = re.sub(
        r"--xla_force_host_platform_device_count=\S+",
        "",
        environment.get("XLA_FLAGS", ""),
    ).split()
    flags = [f"--xla_force_host_platform_device_count={max(chains, n_cpus)}"]
    if n_cpus == 1:
        flags += [
            "--xla_cpu_multi_thread_eigen=false",
            "intra_op_parallelism_threads=1",
        ]
    environment["XLA_FLAGS"] = " ".join(flags + existing)

    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[variable] = str(n_cpus)

    paths = [os.path.dirname(os.path.abspath(__file__))] + [
        path for path in sys.path if path
    ]
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))

    code = (
        f"import {get_module_name()} as module; module.worker_main({list(cpu_slice)!r})"
    )
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=environment,
    )


def worker_main(cpu_slice):
    """
    Parameters
    ----------
    cpu_slice : list of int
        CPUs this worker is pinned to.

    Returns
    -------
    None

    Notes
    -----
    TODO
    """
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpu_slice)
    else:
        try:
            import psutil

            psutil.Process().cpu_affinity(cpu_slice)
        except Exception:
            pass
    sys.modules.setdefault("__main__", sys.modules[__name__])

    result_stream = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    task_stream = sys.stdin.buffer

    while True:
        try:
            task = receive_object(task_stream)
        except EOFError:
            break
        try:
            send_object(result_stream, ("ok", process_subband(task)))
        except Exception:
            send_object(result_stream, ("error", traceback.format_exc()))


def run_subband_tasks(subband_tasks, cores, chains):
    """
    Parameters
    ----------
    subband_tasks : list of subband_task
        Prepared subbands.
    cores : int or None
        CPUs to use; None uses all available CPUs minus 2.
    chains : int
        Number of NUTS chains per block.

    Returns
    -------
    list of subband_result
        Results in the order of subband_tasks.

    Notes
    -----
    TODO
    """
    if __name__ == "__main__":
        sys.modules.setdefault(get_module_name(), sys.modules[__name__])

    cpus = get_available_cpus()
    if cores is None:
        cores = max(1, len(cpus) - 2)
    cpus = cpus[: max(1, min(cores, len(cpus)))]
    n_workers = max(1, min(len(subband_tasks), len(cpus)))
    cpu_slices = [list(map(int, part)) for part in np.array_split(cpus, n_workers)]

    subband_results = [None] * len(subband_tasks)
    pending = list(range(len(subband_tasks)))
    lock = threading.Lock()

    def drive(cpu_slice):
        worker = start_worker(cpu_slice, chains)
        try:
            while True:
                with lock:
                    if not pending:
                        break
                    index = pending.pop(0)
                send_object(worker.stdin, subband_tasks[index])
                status, payload = receive_object(worker.stdout)
                if status == "error":
                    with lock:
                        pending.clear()
                    raise RuntimeError(
                        f"subband {index} failed in its worker:\n{payload}"
                    )
                subband_results[index] = payload
        finally:
            worker.stdin.close()
            worker.wait()

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        list(executor.map(drive, cpu_slices))

    return subband_results


def run_threads(function, items):
    """
    Parameters
    ----------
    function : callable
        Called as function(item, device).
    items : list
        Items to process, largest first.

    Returns
    -------
    list
        Results in the order of items.

    Notes
    -----
    TODO
    """
    devices = jax.local_devices()
    n_slots = max(1, min(len(items), len(devices), len(get_available_cpus())))

    def run(indexed_item):
        index, item = indexed_item
        return function(item, devices[index % n_slots])

    with ThreadPoolExecutor(max_workers=n_slots) as executor:
        return list(executor.map(run, enumerate(items)))


class BATS:
    """
    Parameters
    ----------
    t : np.ndarray
        Sample times (s), shape (n,), near-uniformly sampled.
    d : np.ndarray
        Data, shape (n,).
    f_min, f_max : float
        Frequency range analyzed (Hz).
    Q_min, Q_max : float
        Quality-factor prior range.
    subbands : int, default 12
        Number of subbands.
    filter_order : int, default 8
        Butterworth filter order.
    core_gain : float, default 0.99
        Minimum zero-phase gain |H|^2 at each core edge.
    fit_gain : float, default 0.002
        Zero-phase gain |H|^2 at which each fit band ends.
    f_points, Q_points : int, default 1000, 40
        Grid size (f, Q) of the grid search.
    signal_step : int, default 4
        Signals added between refinements.
    depth : int or None, default None
        Maximum signals per subband; None searches until the Bretthorst
        score drops.
    coupling : float, default 0.707
        Frobenius-norm coupling above which signals are sampled jointly.
    max_block : int or None, default 8
        Largest block of jointly sampled signals; None is unlimited.
    max_condition : float, default 1e4
        Basis condition number above which a model scores -inf.
    block_warmup : int, default 10
        Warmup iterations of block NUTS during the search.
    final_warmup : int, default 50
        Warmup iterations of the final posterior sampling.
    draws : int, default 1000
        Posterior draws per chain in the final sampling.
    chains : int, default 2
        NUTS chains per block.
    return_draws : bool, default False
        Return the posterior draws as well as their summaries.
    logging : bool, default False
        Report progress and diagnostics while running.
    cores : int or None, default None
        CPUs to use; None uses all available CPUs minus 2.
    seed : int or None, default None
        Random seed; None draws fresh entropy.

    Attributes
    ----------
    t0 : float
        Time of the first sample on the input clock (s); set by run().
    fs : float
        Sampling rate (Hz); set by run().
    subband_tasks : list of subband_task
        Prepared subbands; set by run().
    subband_results : list of subband_result
        Results of each subband; set by run().
    results : results
        Combined results; set by run().

    Notes
    -----
    TODO
    """

    def __init__(
        self,
        t,
        d,
        f_min,
        f_max,
        Q_min,
        Q_max,
        *,
        subbands=12,
        filter_order=8,
        core_gain=0.99,
        fit_gain=0.002,
        f_points=1000,
        Q_points=40,
        signal_step=4,
        depth=None,
        coupling=0.707,
        max_block=8,
        max_condition=1e4,
        block_warmup=10,
        final_warmup=50,
        draws=1000,
        chains=2,
        return_draws=False,
        logging=False,
        cores=None,
        seed=None,
    ):
        self.t = t
        self.d = d

        self.f_min = f_min
        self.f_max = f_max
        self.Q_min = Q_min
        self.Q_max = Q_max

        self.subbands = subbands
        self.filter_order = filter_order
        self.core_gain = core_gain
        self.fit_gain = fit_gain
        self.f_points = f_points
        self.Q_points = Q_points
        self.signal_step = signal_step
        self.depth = depth
        self.coupling = coupling
        self.max_block = max_block
        self.max_condition = max_condition
        self.block_warmup = block_warmup
        self.final_warmup = final_warmup
        self.draws = draws
        self.chains = chains
        self.return_draws = return_draws
        self.logging = logging
        self.cores = cores
        self.seed = seed

    def _preprocess(self):
        """
        Returns
        -------
        None

        Notes
        -----
        TODO
        """
        self.t0 = self.t[0]
        self.t = self.t - self.t0
        self.fs = 1.0 / np.mean(np.diff(self.t))

        domains = get_domains(
            self.t,
            self.d,
            self.fs,
            self.f_min,
            self.f_max,
            self.Q_min,
            self.Q_max,
            self.subbands,
            self.filter_order,
            self.core_gain,
            self.fit_gain,
        )
        seeds = np.random.SeedSequence(self.seed).spawn(len(domains))

        hyper = subband_hyper(
            filter_order=self.filter_order,
            signal_step=self.signal_step,
            depth=self.depth,
            coupling_condition=self.coupling,
            max_block=self.max_block,
            max_condition=self.max_condition,
            f_points=self.f_points,
            Q_points=self.Q_points,
            block_warmup=self.block_warmup,
            final_warmup=self.final_warmup,
            draws=self.draws,
            chains=self.chains,
            return_draws=self.return_draws,
            logging=self.logging,
            seed=None,
        )

        self.subband_tasks = [
            get_subband_task(
                self.t,
                self.d,
                self.fs,
                subband_domain,
                replace(hyper, seed=subband_seed),
            )
            for subband_domain, subband_seed in zip(domains, seeds)
        ]

    def _process(self):
        """
        Returns
        -------
        None

        Notes
        -----
        TODO
        """
        self.subband_results = run_subband_tasks(
            self.subband_tasks, self.cores, self.chains
        )

    def _postprocess(self):
        """
        Returns
        -------
        None

        Notes
        -----
        TODO
        """
        results = combine_subband_results(
            self.subband_tasks, self.subband_results, self.t0
        )

        self.results = results

    def run(self):
        """
        Returns
        -------
        results
            Signals, uncertainties and diagnostics of every subband.

        Notes
        -----
        TODO
        """
        self._preprocess()
        self._process()
        self._postprocess()

        return self.results
    