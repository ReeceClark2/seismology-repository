from dataclasses import dataclass, replace
import numpy as np


@dataclass
class domain():
    f_fit_min: float
    f_fit_max: float
    f_filter_min: float
    f_filter_max: float
    f_core_min: float
    f_core_max: float
    Q_min: float
    Q_max: float


@dataclass
class subband_filter():
    sos: np.ndarray
    poles: np.ndarray
    fs: float
    B_eff: float


@dataclass
class transients():
    z: np.ndarray
    tau: np.ndarray
    basis: np.ndarray
    raw_to_basis: np.ndarray


@dataclass
class subband_hyper():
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
class subband_task():
    t: np.ndarray
    d: np.ndarray
    N: float

    domain: domain

    subband_filter: subband_filter

    transients: transients

    subband_hyper: subband_hyper


@dataclass
class checkpoint():
    signals: np.ndarray
    score: float | None
    refined: bool


@dataclass
class subband_result():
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
class results():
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


def get_domains(t, d, fs, f_min, f_max, Q_min, Q_max, subbands, filter_order, core_gain, fit_gain, f_points, Q_points):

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

    return factor


def filter_data(t, d, subband_filter, factor):

    return t, d


def get_transients(t, subband_filter):

    return transients


def get_effective_samples(t, subband_filter, transients):

    return N


def get_subband_task(t, d, fs, domain, subband_hyper):

    return subband_task


def get_log_prob(t, d, N, signals, transients):

    return log_prob


def get_fisher_precision(t, d, N, signals, transients):

    return precision


def get_condition_number(t, signals):

    return condition_number


def get_bretthorst_evidence(t, d, N, signals, transients, domain, max_condition):

    return score


def sort_signals(signals):

    return signals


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


def get_subband_result(subband_task, best_checkpoint, checkpoints, draws, amplitude_draws):

    return subband_result


def process_subband(subband_task):
    greedy_seed, bisect_seed, posterior_seed, amplitude_seed = subband_task.subband_hyper.seed.spawn(4)

    checkpoints = run_greedy(subband_task, greedy_seed)
    best_checkpoint = bisect(subband_task, checkpoints, bisect_seed)
    draws = sample_posterior(subband_task, best_checkpoint.signals, posterior_seed)
    amplitude_draws = get_amplitudes(subband_task, draws, amplitude_seed)

    return get_subband_result(subband_task, best_checkpoint, checkpoints, draws, amplitude_draws)


def get_executor(n_tasks, cores, chains):

    return executor


def combine_subband_results(subband_tasks, subband_results, t0):

    return results


class model():
    def __init__(self,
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
                 seed=None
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

        domains = get_domains(self.t, self.d, self.fs, self.f_min, self.f_max, self.Q_min, self.Q_max,
                              self.subbands, self.filter_order, self.core_gain, self.fit_gain,
                              self.f_points, self.Q_points)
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
            get_subband_task(self.t, self.d, self.fs, subband_domain, replace(hyper, seed=subband_seed))
            for subband_domain, subband_seed in zip(domains, seeds)
        ]

    def _process(self):
        with get_executor(len(self.subband_tasks), self.cores, self.chains) as executor:
            subband_results = list(executor.map(process_subband, self.subband_tasks))

        self.subband_results = subband_results

    def _postprocess(self):
        results = combine_subband_results(self.subband_tasks, self.subband_results, self.t0)

        self.results = results

    def run(self):
        self._preprocess()
        self._process()
        self._postprocess()

        return self.results