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


@dataclass
class SBCResult:
    ranks: np.ndarray  # (n_sims, D)
    n_posterior_samples: int


def run_sbc(
    posterior,
    prior,
    simulator,
    n_sims: int = 200,
    n_posterior_samples: int = 1000,
    seed: int = 0,
) -> SBCResult:
    """Simulation-based calibration.

    Parameters
    ----------
    posterior : sbi Posterior
        A single posterior (call once per ensemble member if needed).
    prior : torch.distributions.Distribution
    simulator : Callable[[Tensor], Tensor]
    n_sims : int
        Number of (theta_true, x_sim) pairs. 200 is a reasonable
        default for ~3 parameters; more for sharper rank histograms.
    n_posterior_samples : int
        Posterior samples per simulation; the rank lives in
        [0, n_posterior_samples - 1].
    seed : int

    Returns
    -------
    SBCResult
    """
    # TODO(claude-code): implement.
    # Steps:
    #   1. Seed.
    #   2. theta_true = prior.sample((n_sims,))   shape (n_sims, D)
    #      x_sim       = simulator(theta_true)    shape (n_sims, N)
    #   3. For each i: samples = posterior.sample((n_posterior_samples,), x=x_sim[i])
    #      rank_i = (samples < theta_true[i]).sum(0)   shape (D,)
    #   4. Stack ranks into (n_sims, D).
    #
    # sbi provides utilities for this (sbi.analysis.sbc); using them is fine
    # and recommended over a hand-rolled loop. The hand-rolled version is the
    # fallback if the API drifts.
    raise NotImplementedError


def run_coverage(
    posterior,
    prior,
    simulator,
    n_sims: int = 500,
    nominal_levels: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Empirical coverage at a grid of nominal credible levels.

    Returns
    -------
    nominal : array (L,)
        Nominal credible levels.
    empirical : array (L, D)
        Empirical coverage rate, per parameter.
    """
    # TODO(claude-code): for each sim:
    #   theta_true ~ prior; x = simulator(theta_true);
    #   samples = posterior.sample((n_post,), x=x).
    #   For each nominal level alpha:
    #     compute the alpha-credible interval per parameter from samples;
    #     check whether theta_true is inside.
    #   Average over sims -> empirical coverage at alpha.
    raise NotImplementedError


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
