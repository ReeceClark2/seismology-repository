"""Probability surface of a single damped test signal under weak,
moderate and strong white noise (figure probability_surfaces_1).

The test signal is F(t) = A exp(-k t) sin(omega t + phi) with A = 1e-9
m/s^2, omega = 5e-3 rad/s, k = 5e-7 1/s (Q = omega / 2k = 5000) and
phi = pi, analogous to 0S0 after the 2011 Tohoku event. White noise of
variance sigma^2 is added to the record, with SNR the ratio of the RMS
signal to the RMS noise, SNR = (F^T F / (N sigma^2))^(1/2), so sigma =
RMS(F) / SNR. The record is not filtered and has no transients: every
sample is independent (N = n), and get_probability_surface (the
Student-t posterior) is evaluated for one signal on a grid uniform in f
and log Q. Each surface panel spans a window that narrows as
SNR^-WINDOW_EXPONENT, and its grid covers that window.

Run with pytest for the check, or as a script to write the figure:
    python test_probability_surface_figure.py [output stem]
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import bats_prod as bats  # noqa: E402  (rename to the package name)

# Test signal and noise ------------------------------------------------
A = 1e-9  # m/s^2
OMEGA = 5e-3  # rad/s
K = 5e-7  # 1/s
PHI = np.pi
F_TRUE = OMEGA / (2 * np.pi)  # about 0.7958 mHz
Q_TRUE = OMEGA / (2 * K)  # 5000
SNRS = (100, 10, 1)  # RMS(F) / sigma
SEED = 2013

SAMPLING_RATE = 1  # Hz (1 s)
DAYS = 14

# Grid -----------------------------------------------------------------
# Window of the SNR 1 panel; each panel's half-widths scale as
# SNR^-WINDOW_EXPONENT, centred on the true f and Q.
F_HALF_WIDTH = 30.0  # nHz
Q_HALF_WIDTH = np.log(1.5)  # in log Q: Q_TRUE / 1.25 to Q_TRUE * 1.25
WINDOW_EXPONENT = 1
F_POINTS, Q_POINTS = 601, 301

# Plot settings --------------------------------------------------------
# BATS colours (Okabe-Ito): data black, fitted model vermillion,
# residual blue, true model bluish green (dashed when drawn as a line).
COLOURS = dict(data="#000000", model="#D55E00", residual="#0072B2", truth="#009E73")
# Full-width LaTeX figure: FIGURE_WIDTH = \textwidth in inches (print it
# with \showthe\textwidth, in pt, and divide by 72.27) and include with
# width=\linewidth so fonts appear at their set size.
FIGURE_WIDTH = 6.5  # inches (article class, letter paper, 1 in margins)
FIGURE_SIZE = (FIGURE_WIDTH, 0.64 * FIGURE_WIDTH)
HEIGHT_RATIOS = (1.0, 1.4)  # time-series row, surface row
COLOUR_BAR_WIDTH = 0.06  # relative to a panel
FONT_SIZE, TICK_SIZE = 8, 7
TIME_LIMITS = (0.0, DAYS)  # days, all time series
ACCELERATION_LIMITS = None  # nm/s^2, all time series; None = shared auto
LINE = dict(color=COLOURS["data"], linewidth=0.3)
COLOUR_MAP = "Greys"
LOG_PROB_FLOOR = -10.0  # colour scale: log p - max log p, from floor to 0
TRUE_MARKER = dict(
    marker="o",
    color=COLOURS["truth"],
    markersize=4,
    linestyle="none",
    label="True",
)
MAXIMUM_MARKER = dict(
    marker="o",
    color=COLOURS["model"],
    markersize=4,
    linestyle="none",
    label="Estimate",
)
LEGEND = dict(loc="lower left", fontsize=TICK_SIZE, frameon=False)
PANEL_LABELS = "abcdef"
TIME_LABEL = "Time (days)"
ACCELERATION_LABEL = "Acceleration (nm s$^{-2}$)"
F_LABEL = r"$f - f_{\mathrm{true}}$ (nHz)"
Q_LABEL = "$Q$"
COLOUR_LABEL = r"$\log P - \max (\log P)$"
OUTPUT_FORMATS = ("pdf", "png")
DPI = 300


def get_window(snr):
    """f limits (nHz from F_TRUE) and Q limits of the panel at snr."""
    scale = snr**-WINDOW_EXPONENT
    f_limits = (-F_HALF_WIDTH * scale, F_HALF_WIDTH * scale)
    Q_limits = Q_TRUE * np.exp(np.array([-Q_HALF_WIDTH, Q_HALF_WIDTH]) * scale)
    return f_limits, tuple(Q_limits)


def get_signal(t):
    return A * np.exp(-K * t) * np.sin(OMEGA * t + PHI)


def get_surfaces():
    """For each SNR: t (s) and d, and f_space, Q_space, log_prob."""
    t = np.arange(0, DAYS * 86400, 1 / SAMPLING_RATE)
    signal = get_signal(t)
    unit_noise = np.random.default_rng(SEED).standard_normal(t.size)
    unit_noise = (unit_noise - unit_noise.mean()) / unit_noise.std()
    surfaces = []
    for snr in SNRS:
        d = signal + np.sqrt(np.mean(signal**2)) / snr * unit_noise
        f_limits, Q_limits = get_window(snr)
        f_space, Q_space, log_prob = bats.get_probability_surface(
            t,
            d,
            F_TRUE + 1e-9 * f_limits[0],
            F_TRUE + 1e-9 * f_limits[1],
            *Q_limits,
            F_POINTS,
            Q_POINTS,
        )  # no filter or transients: N = n by default
        surfaces.append((t, d, f_space, Q_space, log_prob))
    return surfaces


def get_maximum(f_space, Q_space, log_prob):
    i, j = np.unravel_index(np.argmax(log_prob), log_prob.shape)
    return f_space[i], Q_space[j]


def test_grid_maximum_recovers_test_signal():
    resolution = 1 / (DAYS * 86400)  # Rayleigh frequency resolution (Hz)
    for snr, (t, d, f_space, Q_space, log_prob) in zip(SNRS, get_surfaces()):
        f_hat, Q_hat = get_maximum(f_space, Q_space, log_prob)
        assert np.all(np.isfinite(log_prob))
        assert abs(f_hat - F_TRUE) < 0.5 * resolution, snr
        assert abs(np.log(Q_hat / Q_TRUE)) < np.log(1.1), snr
        _, estimated_snr = bats.get_snr(t, d, [f_hat, Q_hat])
        assert abs(estimated_snr / snr - 1) < 0.05, snr


def print_estimates(surfaces):
    """Grid maximum (f, Q), its amplitude and phase, and the noise
    variance and SNR, from bats, for each SNR; truth in the first
    row."""
    print(
        f"{'SNR':>5} {'f (mHz)':>10} {'Q':>6} {'A (nm/s2)':>10} {'phi (rad)':>10}"
        f" {'true s2':>11} {'est. s2':>11} {'rel. diff':>9} {'est. SNR':>9}  (s2 in nm2/s4)"
    )
    print(f"{'true':>5} {1e3 * F_TRUE:10.6f} {Q_TRUE:6.0f} {1e9 * A:10.4f} {PHI:10.4f}")
    for snr, (t, d, f_space, Q_space, log_prob) in zip(SNRS, surfaces):
        f_hat, Q_hat = get_maximum(f_space, Q_space, log_prob)
        (A_hat,), (phi_hat,) = bats.get_amplitude_phase(t, d, [f_hat, Q_hat])
        noise_variance, estimated_snr = bats.get_snr(t, d, [f_hat, Q_hat])
        true_variance = np.mean(get_signal(t) ** 2) / snr**2
        print(
            f"{snr:>5} {1e3 * f_hat:10.6f} {Q_hat:6.0f} {1e9 * A_hat:10.4f}"
            f" {phi_hat:10.4f} {1e18 * true_variance:11.4e}"
            f" {1e18 * noise_variance:11.4e}"
            f" {noise_variance / true_variance - 1:9.2%}"
            f" {estimated_snr:9.5g}"
        )


def plot(stem):
    surfaces = get_surfaces()
    print_estimates(surfaces)
    if ACCELERATION_LIMITS is None:
        peak = 1.05e9 * max(np.max(np.abs(d)) for _, d, *_ in surfaces)
        acceleration_limits = (-peak, peak)
    else:
        acceleration_limits = ACCELERATION_LIMITS
    q_formatter = matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}")

    fig, grid = plt.subplots(
        2,
        4,
        figsize=FIGURE_SIZE,
        gridspec_kw={
            "height_ratios": HEIGHT_RATIOS,
            "width_ratios": (1, 1, 1, COLOUR_BAR_WIDTH),
        },
    )
    axes, colour_axis = grid[:, :3], grid[1, 3]
    grid[0, 3].axis("off")
    for column, (snr, (t, d, f_space, Q_space, log_prob)) in enumerate(
        zip(SNRS, surfaces)
    ):
        ax = axes[0, column]
        ax.plot(t / 86400, 1e9 * d, rasterized=True, **LINE)
        ax.set_xlim(*TIME_LIMITS)
        ax.set_ylim(*acceleration_limits)
        ax.set_xlabel(TIME_LABEL)
        ax.set_title(f"({PANEL_LABELS[column]}) SNR {snr}", loc="left")

        ax = axes[1, column]
        f_limits, Q_limits = get_window(snr)
        mesh = ax.pcolormesh(
            1e9 * (f_space - F_TRUE),
            Q_space,
            np.maximum(log_prob - log_prob.max(), LOG_PROB_FLOOR).T,
            shading="auto",
            cmap=COLOUR_MAP,
            vmin=LOG_PROB_FLOOR,
            vmax=0,
            rasterized=True,
        )
        f_hat, Q_hat = get_maximum(f_space, Q_space, log_prob)
        ax.plot(0.0, Q_TRUE, **TRUE_MARKER)
        ax.plot(1e9 * (f_hat - F_TRUE), Q_hat, **MAXIMUM_MARKER)
        ax.set_xlim(*f_limits)
        ax.set_yscale("log")
        ax.set_ylim(*Q_limits)
        ax.yaxis.set_major_formatter(q_formatter)
        ax.yaxis.set_minor_formatter(q_formatter)
        ax.set_xlabel(F_LABEL)
        ax.set_title(f"({PANEL_LABELS[column + 3]})", loc="left")

    axes[0, 0].set_ylabel(ACCELERATION_LABEL)
    axes[1, 0].set_ylabel(Q_LABEL)
    axes[1, 0].legend(**LEGEND)
    for ax in axes.flat:
        ax.tick_params(which="both", labelsize=TICK_SIZE)
        ax.xaxis.label.set_size(FONT_SIZE)
        ax.yaxis.label.set_size(FONT_SIZE)
        ax.title.set_size(FONT_SIZE + 1)
    for ax in axes[0, 1:]:  # shared time-series scales: values on the left
        ax.tick_params(which="both", labelleft=False)
    colour_bar = fig.colorbar(mesh, cax=colour_axis)
    colour_bar.set_label(COLOUR_LABEL, fontsize=FONT_SIZE)
    colour_bar.ax.tick_params(labelsize=TICK_SIZE)
    fig.tight_layout()
    for extension in OUTPUT_FORMATS:
        fig.savefig(f"{stem}.{extension}", dpi=DPI)


if __name__ == "__main__":
    plot(sys.argv[1] if len(sys.argv) > 1 else "probability_surfaces_1")