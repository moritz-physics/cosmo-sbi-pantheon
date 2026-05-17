"""emcee-based MCMC reference posterior.

The MCMC posterior is the ground truth against which NPE is validated.
It must be trustworthy. We use emcee's affine-invariant ensemble
sampler with:
    * Multiple walkers per dim (default 4*D).
    * Initialisation by sampling from the prior.
    * Burn-in discarded based on integrated autocorrelation time (tau).
    * Thinning by tau/2 to deliver near-independent samples.

The likelihood uses the full Pantheon+ covariance (cached Cholesky);
the prior uses :mod:`cosmo_sbi.priors`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class MCMCResult:
    """Container for emcee output and diagnostics."""

    samples: np.ndarray  # (n_samples, D), post-burn-in and thinned
    log_prob: np.ndarray  # (n_samples,)
    tau: np.ndarray  # (D,) integrated autocorrelation time per dim
    acceptance_fraction: float
    n_walkers: int
    n_steps: int
    burnin: int
    thin: int


def run_mcmc(
    z_obs: torch.Tensor,
    mu_obs: torch.Tensor,
    cov_chol: torch.Tensor,
    model: str,
    n_walkers: int | None = None,
    n_steps: int = 20000,
    seed: int = 0,
    progress: bool = True,
) -> MCMCResult:
    """Run emcee on the analytic Gaussian likelihood for LCDM or wCDM.

    Parameters
    ----------
    z_obs, mu_obs, cov_chol : tensors
        Pantheon+ observation pieces (see :class:`cosmo_sbi.data.PantheonData`).
    model : {"lcdm", "wcdm"}
    n_walkers : int or None
        Number of walkers. Default ``max(2 * D, 32)``.
    n_steps : int
        Total MCMC steps per walker, including burn-in.
    seed : int
        RNG seed; sets np.random and emcee state.
    progress : bool
        Show a tqdm progress bar.

    Returns
    -------
    MCMCResult
    """
    # TODO(claude-code): implement.
    # Steps:
    #   1. Pull prior bounds and dimension from priors.py based on model.
    #   2. Define a log-posterior closure:
    #        def log_post(theta_np):
    #          theta = torch.as_tensor(theta_np)
    #          lp = log_prior(theta, model)
    #          if not torch.isfinite(lp).item():
    #              return -np.inf
    #          mu_model = distance_modulus(luminosity_distance(z_obs,
    #              theta[0], theta[1], theta[2], w0=theta[3] if model=='wcdm' else None))
    #          ll = gaussian_log_likelihood(mu_model, mu_obs, cov_chol)
    #          return float(lp + ll)
    #      OR vectorize the log-posterior over the whole walker batch for
    #      a real speedup (emcee.EnsembleSampler(vectorize=True)). Vectorized
    #      form is preferred.
    #   3. Initialise walkers from prior.sample((n_walkers,)).
    #   4. Run for n_steps with `sampler.run_mcmc(..., progress=progress)`.
    #   5. Compute tau via sampler.get_autocorr_time(quiet=True); if any
    #      component is undefined, print a warning and use n_steps // 50.
    #   6. burnin = int(2 * tau.max()); thin = int(0.5 * tau.min()).
    #   7. flat = sampler.get_chain(discard=burnin, thin=thin, flat=True).
    #   8. Return MCMCResult with diagnostics.
    raise NotImplementedError("see TODO in mcmc.run_mcmc")


def save_mcmc(result: MCMCResult, path) -> None:
    """Persist the chain and diagnostics to disk (npz)."""
    np.savez(
        path,
        samples=result.samples,
        log_prob=result.log_prob,
        tau=result.tau,
        acceptance_fraction=result.acceptance_fraction,
        n_walkers=result.n_walkers,
        n_steps=result.n_steps,
        burnin=result.burnin,
        thin=result.thin,
    )


def load_mcmc(path) -> MCMCResult:
    d = np.load(path)
    return MCMCResult(
        samples=d["samples"],
        log_prob=d["log_prob"],
        tau=d["tau"],
        acceptance_fraction=float(d["acceptance_fraction"]),
        n_walkers=int(d["n_walkers"]),
        n_steps=int(d["n_steps"]),
        burnin=int(d["burnin"]),
        thin=int(d["thin"]),
    )
