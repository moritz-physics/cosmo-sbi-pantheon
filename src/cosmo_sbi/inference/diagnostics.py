"""Posterior calibration diagnostics for NPE.

Three diagnostics, in order of priority:

1. **SBC (Simulation-Based Calibration; Talts et al. 2018).** For each
   of n_sims draws from the prior:
       theta_true ~ prior
       x_sim      = simulator(theta_true)
       samples    ~ posterior(theta | x_sim)
       rank       = # samples below theta_true
   Under correct calibration the ranks are uniform on
   [0, n_posterior_samples - 1]. Deviations diagnose miscalibration.

2. **Coverage / TARP-style (Hermans et al. 2021; Lemos et al. 2023).**
   Empirical coverage at each nominal credible level. Should track the
   diagonal.

3. **Posterior predictive checks.** theta ~ posterior(theta | x_obs),
   x_rep ~ simulator(theta). Compare x_rep distribution to x_obs.
   Detects forward-model misspecification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats

from ..utils import set_seed

try:
    from tqdm import tqdm
    _HAVE_TQDM = True
except ImportError:  # pragma: no cover - tqdm is a soft dependency
    _HAVE_TQDM = False


@dataclass
class SBCResult:
    ranks: np.ndarray  # (n_sims, D)
    n_posterior_samples: int


def sbc_ks(ranks: np.ndarray, n_posterior_samples: int):
    """KS-uniformity test and shape interpretation of SBC ranks.

    Returns a list of (ks_stat, ks_p, interpretation) — one per parameter.

    Under correct calibration the normalised ranks are uniform on [0, 1].
    When the KS test rejects uniformity, the *shape* of the deviation
    diagnoses the failure mode:
      - sloped histogram (rank mean far from 0.5)  -> biased
      - more mass at the extremes (variance > 1/12) -> overconfident
      - more mass in the middle (variance < 1/12)   -> underconfident
    """
    out = []
    for d in range(ranks.shape[1]):
        r = ranks[:, d] / n_posterior_samples  # normalised to [0, 1]
        ks_stat, ks_p = stats.kstest(r, "uniform")
        if ks_p > 0.05:
            interp = "uniform — well calibrated"
        elif abs(r.mean() - 0.5) > 0.04:
            interp = "biased (sloped histogram)"
        elif r.var() > 1.0 / 12.0:
            interp = "overconfident (U-shaped)"
        else:
            interp = "underconfident (inverted-U)"
        out.append((float(ks_stat), float(ks_p), interp))
    return out


def run_sbc(
    posterior,
    prior,
    simulator,
    n_sims: int = 500,
    n_posterior_samples: int = 1000,
    seed: int = 0,
    param_names: list[str] | None = None,
) -> SBCResult:
    """Simulation-based calibration (Talts et al. 2018).

    Parameters
    ----------
    posterior : sbi Posterior
        A single posterior (call once per ensemble member if needed).
    prior : torch.distributions.Distribution
    simulator : Callable[[Tensor], Tensor]
    n_sims : int
        Number of (theta_true, x_sim) pairs.
    n_posterior_samples : int
        Posterior samples per simulation; the rank lives in
        [0, n_posterior_samples].
    seed : int
    param_names : list[str] or None
        Parameter labels for the printed KS table.

    Returns
    -------
    SBCResult
    """
    set_seed(seed)

    theta_true = prior.sample((n_sims,))  # (n_sims, D)
    x_sim = simulator(theta_true)  # (n_sims, x_dim)
    D = theta_true.shape[1]
    ranks = np.empty((n_sims, D), dtype=int)

    iterator = range(n_sims)
    if _HAVE_TQDM:
        iterator = tqdm(iterator, desc="SBC")
    for i in iterator:
        samples = posterior.sample(
            (n_posterior_samples,), x=x_sim[i], show_progress_bars=False
        )  # (n_posterior_samples, D)
        ranks[i] = (samples < theta_true[i]).sum(0).numpy()
        if not _HAVE_TQDM and (i + 1) % 50 == 0:
            print(f"  SBC {i + 1}/{n_sims}")

    result = SBCResult(ranks=ranks, n_posterior_samples=n_posterior_samples)

    names = param_names or [f"param_{d}" for d in range(D)]
    table = sbc_ks(ranks, n_posterior_samples)
    print("┌──────────────┬──────────┬────────┬────────────────────────────┐")
    print("│ Parameter    │ KS stat  │ KS p   │ Interpretation             │")
    print("├──────────────┼──────────┼────────┼────────────────────────────┤")
    for name, (ks_stat, ks_p, interp) in zip(names, table):
        print(f"│ {name:<12} │ {ks_stat:>8.4f} │ {ks_p:>6.3f} │ {interp:<26} │")
    print("└──────────────┴──────────┴────────┴────────────────────────────┘")

    return result


def run_coverage(
    posterior,
    prior,
    simulator,
    n_sims: int = 300,
    nominal_levels: np.ndarray | None = None,
    seed: int = 0,
    n_posterior_samples: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Empirical coverage at a grid of nominal credible levels.

    For each test case the central credible interval at every nominal
    level is read off the posterior samples per parameter, and we check
    whether the truth falls inside. A calibrated posterior tracks the
    diagonal: empirical coverage == nominal level.

    Returns
    -------
    nominal : array (L,)
        Nominal credible levels.
    empirical : array (D, L)
        Empirical coverage rate, per parameter.
    """
    set_seed(seed)
    if nominal_levels is None:
        nominal_levels = np.linspace(0.05, 0.95, 19)

    theta_true = prior.sample((n_sims,))
    x_sim = simulator(theta_true)
    tt = theta_true.numpy()
    D = tt.shape[1]
    L = len(nominal_levels)

    lo_q = (1.0 - nominal_levels) / 2.0  # (L,)
    hi_q = (1.0 + nominal_levels) / 2.0
    covered = np.zeros((D, L))

    iterator = range(n_sims)
    if _HAVE_TQDM:
        iterator = tqdm(iterator, desc="coverage")
    for i in iterator:
        samples = posterior.sample(
            (n_posterior_samples,), x=x_sim[i], show_progress_bars=False
        ).numpy()
        for d in range(D):
            lo = np.quantile(samples[:, d], lo_q)  # (L,)
            hi = np.quantile(samples[:, d], hi_q)
            covered[d] += (lo <= tt[i, d]) & (tt[i, d] <= hi)
        if not _HAVE_TQDM and (i + 1) % 50 == 0:
            print(f"  coverage {i + 1}/{n_sims}")

    empirical = covered / n_sims  # (D, L)
    return nominal_levels, empirical


def posterior_predictive(
    posterior_samples: torch.Tensor,
    simulator,
    add_noise: bool = True,
) -> torch.Tensor:
    """Draw posterior predictive observations.

    Parameters
    ----------
    posterior_samples : tensor (n_draws, D)
        theta draws from the posterior at the observed x.
    simulator : Callable
        Forward simulator. If you want noise-free predictive bands,
        pass a simulator built with add_noise=False (or modify the
        flag downstream).
    add_noise : bool
        Forwarded to the underlying simulator if the simulator
        supports the kwarg; many wrappers won't. Keep both options
        explicit in the calling script.

    Returns
    -------
    x_predictive : tensor (n_draws, N)
    """
    # TODO(claude-code): simulator(posterior_samples). Document whether
    # the caller's simulator already includes noise (if it was built via
    # make_sbi_simulator, it does).
    raise NotImplementedError
