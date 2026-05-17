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

import numpy as np
import torch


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
    # TODO(claude-code): implement.
    # Steps:
    #   1. Define prior_transform(u) mapping the unit cube [0,1]^D to
    #      the prior box (using priors.PRIOR_LOW_*, PRIOR_HIGH_*).
    #   2. Define log_likelihood(theta) using cosmology.luminosity_distance
    #      and data.gaussian_log_likelihood (INCLUDING the log-det term;
    #      evidence requires the full normalization).
    #   3. sampler = dynesty.NestedSampler(loglike, prior_transform,
    #         ndim=D, nlive=n_live, rstate=np.random.default_rng(seed))
    #      sampler.run_nested()
    #   4. res = sampler.results; logz = res.logz[-1]; logz_err = res.logzerr[-1].
    #   5. samples = res.samples; weights = np.exp(res.logwt - res.logz[-1]).
    #   6. Return EvidenceResult.
    raise NotImplementedError("see TODO in model_comparison.compute_evidence")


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
