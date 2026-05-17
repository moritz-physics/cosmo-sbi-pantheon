"""Prior distributions for cosmological parameters.

The priors are independent uniform (BoxUniform) on the ranges
documented in CLAUDE.md. We use sbi's ``BoxUniform`` which is a
``torch.distributions.Independent(Uniform(...))`` under the hood, so
the same prior object is consumed by both the NPE training loop and
the emcee likelihood evaluator.

Curvature is NOT enforced flat: Omega_k = 1 - Omega_m - Omega_Lambda
follows from sampling Omega_m and Omega_Lambda independently. The
prior on Omega_k is therefore the convolution of the two box priors,
roughly triangular on roughly [-0.3, 0.4].

Parameter ordering is fixed:
    LCDM:  [Omega_m, Omega_Lambda, H0]
    wCDM:  [Omega_m, Omega_Lambda, H0, w0]
"""

from __future__ import annotations

import torch
from sbi.utils import BoxUniform

# Bounds; keep these in sync with CLAUDE.md
PRIOR_LOW_LCDM = torch.tensor([0.15, 0.45, 60.0])
PRIOR_HIGH_LCDM = torch.tensor([0.50, 0.80, 80.0])

PRIOR_LOW_WCDM = torch.tensor([0.15, 0.45, 60.0, -1.5])
PRIOR_HIGH_WCDM = torch.tensor([0.50, 0.80, 80.0, -0.5])

PARAM_NAMES_LCDM = ["Omega_m", "Omega_Lambda", "H0"]
PARAM_NAMES_WCDM = ["Omega_m", "Omega_Lambda", "H0", "w0"]


def prior_lcdm() -> BoxUniform:
    """3-parameter LCDM box prior."""
    return BoxUniform(low=PRIOR_LOW_LCDM, high=PRIOR_HIGH_LCDM)


def prior_wcdm() -> BoxUniform:
    """4-parameter wCDM box prior (free w0)."""
    return BoxUniform(low=PRIOR_LOW_WCDM, high=PRIOR_HIGH_WCDM)


def log_prior(theta: torch.Tensor, model: str) -> torch.Tensor:
    """Log-prior density at theta.

    Returns -inf outside the box; constant inside. Useful for emcee
    where the proposal is unconstrained and out-of-bounds proposals
    should be rejected (not clipped).

    Parameters
    ----------
    theta : tensor of shape (..., D)
    model : {"lcdm", "wcdm"}

    Returns
    -------
    log_p : tensor of shape (...)
    """
    if model == "lcdm":
        prior = prior_lcdm()
    elif model == "wcdm":
        prior = prior_wcdm()
    else:
        raise ValueError(f"unknown model {model!r}; expected 'lcdm' or 'wcdm'")
    return prior.log_prob(theta)
