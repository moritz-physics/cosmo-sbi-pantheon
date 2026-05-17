"""Bayesian model comparison via nested sampling.

Computes log Z (the marginal likelihood / evidence) for LCDM and wCDM
separately on the actual Pantheon+ observation, then reports

    log BF = log Z_wCDM - log Z_LCDM

We use ``dynesty`` on the analytic Gaussian likelihood. The NPE
posterior is NOT used here — model evidence from a flow requires
extra machinery (learned ratio estimation, harmonic-mean estimator
on flow samples) and we want the gold-standard reference for the
writeup. The SBI-native alternative is mentioned in docs/writeup.md.

Interpretation (Kass & Raftery 1995):
    |log BF| < 1     : not worth more than a bare mention
    1 <= |log BF| < 3 : positive
    3 <= |log BF| < 5 : strong
    5 <= |log BF|    : very strong
"""

from __future__ import annotations

from dataclasses import dataclass

import dynesty
import numpy as np
import torch

from ..cosmology import distance_modulus, luminosity_distance
from ..data import gaussian_log_likelihood
from ..priors import (
    PRIOR_HIGH_LCDM,
    PRIOR_HIGH_WCDM,
    PRIOR_LOW_LCDM,
    PRIOR_LOW_WCDM,
)


@dataclass
class EvidenceResult:
    log_z: float
    log_z_err: float
    samples: np.ndarray  # (n_eff, D), posterior samples weighted by importance
    weights: np.ndarray  # (n_eff,)
    model: str
    n_live: int


def compute_evidence(
    z_obs: torch.Tensor,
    mu_obs: torch.Tensor,
    cov_chol: torch.Tensor,
    model: str,
    n_live: int = 500,
    seed: int = 0,
) -> EvidenceResult:
    """Run dynesty nested sampling and return log Z + samples.

    Parameters
    ----------
    z_obs, mu_obs, cov_chol : tensors
        Pantheon+ observation.
    model : {"lcdm", "wcdm"}
    n_live : int
        Number of live points. 500 is a reasonable default for
        D=3–4. More for sharper log Z.
    seed : int

    Returns
    -------
    EvidenceResult
    """
    if model == "lcdm":
        low, high = PRIOR_LOW_LCDM.numpy(), PRIOR_HIGH_LCDM.numpy()
    elif model == "wcdm":
        low, high = PRIOR_LOW_WCDM.numpy(), PRIOR_HIGH_WCDM.numpy()
    else:
        raise ValueError(f"unknown model {model!r}; expected 'lcdm' or 'wcdm'")
    D = len(low)
    span = high - low

    def prior_transform(u: np.ndarray) -> np.ndarray:
        """Map the unit cube [0,1]^D onto the uniform prior box."""
        return low + u * span

    def log_likelihood(theta: np.ndarray) -> float:
        """Analytic Gaussian log-likelihood at one theta.

        Includes the log-det and 2*pi constants — the evidence needs the
        fully normalised likelihood.
        """
        tt = torch.tensor(theta, dtype=torch.float32)
        Omega_m, Omega_L, H0 = tt[0:1], tt[1:2], tt[2:3]
        w0 = tt[3:4] if model == "wcdm" else None
        d_L = luminosity_distance(z_obs, Omega_m, Omega_L, H0, w0)
        mu_model = distance_modulus(d_L)  # (1, N)
        ll = gaussian_log_likelihood(mu_model, mu_obs, cov_chol)
        return float(ll.reshape(-1)[0])

    sampler = dynesty.NestedSampler(
        log_likelihood,
        prior_transform,
        ndim=D,
        nlive=n_live,
        rstate=np.random.default_rng(seed),
    )
    sampler.run_nested(print_progress=False)
    res = sampler.results

    log_z = float(res.logz[-1])
    log_z_err = float(res.logzerr[-1])
    # Importance weights, normalised so they sum to 1.
    weights = np.exp(res.logwt - res.logz[-1])
    weights = weights / weights.sum()

    return EvidenceResult(
        log_z=log_z,
        log_z_err=log_z_err,
        samples=np.asarray(res.samples),
        weights=weights,
        model=model,
        n_live=n_live,
    )


def log_bayes_factor(ev_wcdm: EvidenceResult, ev_lcdm: EvidenceResult) -> tuple[float, float]:
    """Log Bayes factor wCDM vs LCDM, plus its uncertainty.

    Errors on log Z are roughly independent across models since the
    evidence runs are independent.

    Returns
    -------
    log_bf : float
    log_bf_err : float
    """
    log_bf = ev_wcdm.log_z - ev_lcdm.log_z
    log_bf_err = float(np.sqrt(ev_wcdm.log_z_err**2 + ev_lcdm.log_z_err**2))
    return log_bf, log_bf_err
