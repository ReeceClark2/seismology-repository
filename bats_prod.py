import os
import re
import sys
import pickle
import threading
import traceback
import subprocess
from dataclasses import dataclass, replace
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import jax


def get_cache_dir():
    configured = os.environ.get("BAT_SIGNAL_CACHE")
    if configured:
        return None if configured.lower() == "none" else configured
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
    else:
        base = os.environ.get(
            "XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")
        )
    return os.path.join(base, "bat-signal", "jax")


jax.config.update("jax_enable_x64", True)
_cache_dir = get_cache_dir()
if _cache_dir is not None:
    jax.config.update("jax_compilation_cache_dir", _cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)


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
    SNR: np.ndarray
    subband: np.ndarray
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
    f_points,
    Q_points,
):

    return domains


def get_core_edges(t, d, fs, f_min, f_max, Q_min, Q_max, subbands, f_points, Q_points):

    return edges


def get_filter_band(f_core_min, f_core_max, fs, filter_order, core_gain):

    return f_filter_min, f_filter_max


def get_fit_band(f_filter_min, f_filter_max, fs, filter_order, fit_gain):

    return f_fit_min, f_fit_max


def get_subband_filter(domain, fs, filter_order):

    return subband_filter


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

    return t, d


def get_transients(t, subband_filter):

    return transients


def get_effective_samples(t, subband_filter, transients):

    return N


def get_subband_task(t, d, fs, domain, subband_hyper):
    subband_filter = get_subband_filter(domain, fs, subband_hyper.filter_order)
    factor = get_decimation(domain, fs)
    t_subband, d_subband = filter_data(t, d, subband_filter, factor)
    subband_transients = get_transients(t_subband, subband_filter)
    N = get_effective_samples(t_subband, subband_filter, subband_transients)

    return subband_task(
        t=t_subband,
        d=d_subband,
        N=N,
        domain=domain,
        subband_filter=subband_filter,
        transients=subband_transients,
        subband_hyper=subband_hyper,
    )


def get_log_prob(t, d, N, signals, transients):

    return log_prob


def get_fisher_precision(t, d, N, signals, transients):

    return precision


def get_condition_number(t, signals):

    return condition_number


def get_bretthorst_evidence(t, d, N, signals, transients, domain, max_condition):

    return score


def sort_signals(signals):
    return signals[np.argsort(signals[:, 0])]


def grid_search(subband_task, signals):

    return signal


def get_coupling(precision):

    return coupling


def get_blocks(coupling, coupling_condition, max_block):

    return blocks


def sample_blocks(subband_task, signals, blocks, warmup, draws, chains, seed):

    return block_draws


def map_refine(subband_task, signals):

    return signals


def refine(subband_task, signals, seed):

    return signals


def score_signals(subband_task, signals):

    return score


def run_greedy(subband_task, seed):

    return checkpoints


def bisect(subband_task, checkpoints, seed):

    return best_checkpoint


def sample_posterior(subband_task, signals, seed):

    return draws


def get_amplitudes(subband_task, draws, seed):

    return amplitude_draws


def get_subband_result(
    subband_task, best_checkpoint, checkpoints, draws, amplitude_draws
):

    return subband_result


def process_subband(subband_task):
    greedy_seed, bisect_seed, posterior_seed, amplitude_seed = (
        subband_task.subband_hyper.seed.spawn(4)
    )

    checkpoints = run_greedy(subband_task, greedy_seed)
    best_checkpoint = bisect(subband_task, checkpoints, bisect_seed)
    draws = sample_posterior(subband_task, best_checkpoint.signals, posterior_seed)
    amplitude_draws = get_amplitudes(subband_task, draws, amplitude_seed)

    return get_subband_result(
        subband_task, best_checkpoint, checkpoints, draws, amplitude_draws
    )


def combine_subband_results(subband_tasks, subband_results, t0):

    return results


def get_available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def get_worker_cpus():
    return len(get_available_cpus())


def get_cpu_slices(n_workers, cpus):
    if len(cpus) >= n_workers:
        return [list(map(int, part)) for part in np.array_split(cpus, n_workers)]
    return [[cpus[i % len(cpus)]] for i in range(n_workers)]


def pin_cpus(cpu_slice):
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpu_slice)
        return
    try:
        import psutil

        psutil.Process().cpu_affinity(cpu_slice)
    except Exception:
        pass


def send_object(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(len(data).to_bytes(8, "little"))
    stream.write(data)
    stream.flush()


def receive_object(stream):
    header = stream.read(8)
    if len(header) < 8:
        raise EOFError
    size = int.from_bytes(header, "little")
    data = stream.read(size)
    if len(data) < size:
        raise EOFError
    return pickle.loads(data)


def get_module_name():
    if __name__ != "__main__":
        return __name__
    return os.path.splitext(os.path.basename(os.path.abspath(__file__)))[0]


def get_worker_environment(cpu_slice, chains):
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
    return environment


def start_worker(cpu_slice, chains):
    code = (
        f"import {get_module_name()} as module; module.worker_main({list(cpu_slice)!r})"
    )
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=get_worker_environment(cpu_slice, chains),
    )


def worker_main(cpu_slice):
    pin_cpus(cpu_slice)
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
    if __name__ == "__main__":
        sys.modules.setdefault(get_module_name(), sys.modules[__name__])

    cpus = get_available_cpus()
    if cores is None:
        cores = max(1, len(cpus) - 2)
    cpus = cpus[: max(1, min(cores, len(cpus)))]
    n_workers = max(1, min(len(subband_tasks), len(cpus)))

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
        list(executor.map(drive, get_cpu_slices(n_workers, cpus)))

    return subband_results


def run_threads(function, items):
    devices = jax.local_devices()
    n_slots = max(1, min(len(items), len(devices), get_worker_cpus()))

    def run(indexed_item):
        index, item = indexed_item
        return function(item, devices[index % n_slots])

    with ThreadPoolExecutor(max_workers=n_slots) as executor:
        return list(executor.map(run, enumerate(items)))


class BATS:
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
            self.f_points,
            self.Q_points,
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
        self.subband_results = run_subband_tasks(
            self.subband_tasks, self.cores, self.chains
        )

    def _postprocess(self):
        results = combine_subband_results(
            self.subband_tasks, self.subband_results, self.t0
        )

        self.results = results

    def run(self):
        self._preprocess()
        self._process()
        self._postprocess()

        return self.results
