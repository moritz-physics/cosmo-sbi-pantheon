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

import emcee
import numpy as np
import torch

from ..cosmology import distance_modulus, luminosity_distance
from ..data import gaussian_log_likelihood
from ..priors import log_prior, prior_lcdm, prior_wcdm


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
    # Full raw chain (n_steps, n_walkers, D) — kept in memory so trace
    # plots can show the burn-in region. Not persisted by save_mcmc;
    # load_mcmc leaves it None.
    chain: np.ndarray | None = None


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
        Number of walkers. Default ``max(4 * D, 32)`` (CLAUDE.md
        non-negotiable #2: at least 4 walkers per dimension).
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
    if model == "lcdm":
        D = 3
        prior = prior_lcdm()
    elif model == "wcdm":
        D = 4
        prior = prior_wcdm()
    else:
        raise ValueError(f"unknown model {model!r}; expected 'lcdm' or 'wcdm'")

    n_walkers = n_walkers or max(4 * D, 32)

    # Seed numpy (emcee's affine-invariant moves draw from np.random) and
    # torch (the prior sampler that sets the initial walker positions).
    np.random.seed(seed)
    torch.manual_seed(seed)

    def log_post_vec(theta_batch: np.ndarray) -> np.ndarray:
        """Vectorized log-posterior over the whole walker array.

        theta_batch: (n_walkers, D) -> returns (n_walkers,).
        The forward model runs once for all in-prior walkers; out-of-prior
        walkers get -inf from the prior and are skipped entirely.
        """
        theta_t = torch.tensor(theta_batch, dtype=torch.float32)
        lp = log_prior(theta_t, model)  # (n_walkers,)
        valid = torch.isfinite(lp)

        out = lp.clone()
        if valid.any():
            theta_v = theta_t[valid]
            Omega_m, Omega_L, H0 = theta_v[:, :3].unbind(-1)
            w0 = theta_v[:, 3] if model == "wcdm" else None
            d_L = luminosity_distance(z_obs, Omega_m, Omega_L, H0, w0)
            mu_model = distance_modulus(d_L)  # (n_valid, N)
            ll = gaussian_log_likelihood(mu_model, mu_obs, cov_chol)
            out[valid] = lp[valid] + ll
        out[~valid] = -np.inf
        return out.numpy()

    # Initialise walkers by sampling directly from the prior box.
    p0 = prior.sample((n_walkers,)).numpy()

    sampler = emcee.EnsembleSampler(n_walkers, D, log_post_vec, vectorize=True)
    sampler.run_mcmc(p0, n_steps, progress=progress)

    # Convergence: integrated autocorrelation time.
    try:
        tau = sampler.get_autocorr_time(quiet=False)
    except emcee.autocorr.AutocorrError:
        tau = np.full(D, n_steps / 30.0)
        print(
            f"WARNING: autocorrelation time ill-defined; "
            f"using fallback tau={tau[0]:.0f}"
        )

    burnin = int(2 * tau.max())
    thin = max(1, int(tau.min() / 2))
    flat_samples = sampler.get_chain(discard=burnin, thin=thin, flat=True)
    flat_log_prob = sampler.get_log_prob(discard=burnin, thin=thin, flat=True)
    acceptance = float(np.mean(sampler.acceptance_fraction))

    print(f"  Model:              {model}")
    print(f"  n_walkers:          {n_walkers}")
    print(f"  n_steps:            {n_steps}")
    print(f"  tau (per param):    {np.array2string(tau, precision=1)}")
    print(f"  burn-in discarded:  {burnin}")
    print(f"  thin:               {thin}")
    print(f"  n_eff samples:      {len(flat_samples)}")
    print(f"  acceptance rate:    {acceptance:.3f}")
    if not 0.2 <= acceptance <= 0.5:
        print(
            f"  WARNING: acceptance rate {acceptance:.3f} outside [0.2, 0.5] "
            f"— flags a step-size issue for a production run."
        )

    return MCMCResult(
        samples=flat_samples,
        log_prob=flat_log_prob,
        tau=tau,
        acceptance_fraction=acceptance,
        n_walkers=n_walkers,
        n_steps=n_steps,
        burnin=burnin,
        thin=thin,
        chain=sampler.get_chain(),  # (n_steps, n_walkers, D)
    )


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
