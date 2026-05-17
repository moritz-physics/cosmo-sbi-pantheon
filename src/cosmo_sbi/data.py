"""Pantheon+ data loader.

Loads:
  * The SNe catalog (1701 entries, whitespace-delimited).
  * The full N x N stat+sys covariance matrix (flat text, row-major).

Returns torch tensors ready for the likelihood. See ``data/README.md``
for download instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .utils import DATA_DIR

CATALOG_FILENAME = "Pantheon+SH0ES.dat"
COVARIANCE_FILENAME = "Pantheon+SH0ES_STAT+SYS.cov"


@dataclass(frozen=True)
class PantheonData:
    """Container for the loaded Pantheon+ observation.

    Attributes
    ----------
    z : tensor (N,)
        Hubble-diagram redshift ``zHD``.
    mu : tensor (N,)
        Observed distance modulus ``MU_SH0ES``.
    mu_err_diag : tensor (N,)
        Diagonal uncertainty ``MU_SH0ES_ERR_DIAG``. Only for plotting
        error bars; the likelihood uses the full covariance below.
    cov : tensor (N, N)
        Full stat+sys covariance matrix.
    cov_chol : tensor (N, N)
        Lower-triangular Cholesky factor of cov. Pre-computed so that
        every likelihood evaluation is a single triangular solve.
    """

    z: torch.Tensor
    mu: torch.Tensor
    mu_err_diag: torch.Tensor
    cov: torch.Tensor
    cov_chol: torch.Tensor

    @property
    def n(self) -> int:
        return self.z.shape[0]


def load_pantheon(data_dir: Path = DATA_DIR) -> PantheonData:
    """Load the Pantheon+ catalog and full covariance.

    Parameters
    ----------
    data_dir : Path
        Directory containing the two files; defaults to repo `data/`.

    Returns
    -------
    PantheonData

    Raises
    ------
    FileNotFoundError
        If either file is missing. Points the user at ``data/README.md``.
    """
    # TODO(claude-code): implement.
    # Steps:
    #   1. Read catalog with pd.read_csv(..., sep=r"\s+") and pull out
    #      z, mu, mu_err_diag from columns 'zHD', 'MU_SH0ES',
    #      'MU_SH0ES_ERR_DIAG'.
    #   2. Read covariance: first line is N, then N*N floats one per
    #      line. Reshape to (N, N). Verify symmetric to numerical
    #      tolerance and PSD (eigvalsh > 0 to a small tol). Raise
    #      loudly otherwise — no silent fixups.
    #   3. Compute torch.linalg.cholesky(cov) once, cache.
    #   4. Convert to torch float32 (or float64 if numerics demand —
    #      profile). Return PantheonData.
    # Raise FileNotFoundError with a message pointing at data/README.md
    # if either file is absent.
    raise NotImplementedError("see TODO in data.load_pantheon")


def gaussian_log_likelihood(
    mu_model: torch.Tensor,
    mu_obs: torch.Tensor,
    cov_chol: torch.Tensor,
) -> torch.Tensor:
    """Multivariate Gaussian log-likelihood using a cached Cholesky.

        log L = -0.5 * r.T @ C_inv @ r + const

    where C = L L.T and r = mu_obs - mu_model. The triangular solve
    is the fast path; do not recompute the full Cholesky every call.

    Parameters
    ----------
    mu_model : tensor (..., N)
        Model distance moduli; can be batched in leading dims.
    mu_obs : tensor (N,)
        Observed distance moduli.
    cov_chol : tensor (N, N)
        Lower-triangular Cholesky factor of the covariance.

    Returns
    -------
    log_L : tensor (...)
        Log-likelihood up to an additive constant (the log-det term
        is constant in theta and may be dropped for posterior sampling;
        we keep it for evidence calculations).
    """
    # TODO(claude-code): implement.
    # Steps:
    #   1. r = mu_obs - mu_model (broadcasts over leading dims).
    #   2. Solve L y = r via torch.linalg.solve_triangular; r.T C_inv r
    #      = y.T y, sum over the last axis.
    #   3. The log-det term: 2 * sum(log(diag(L))). Constant in theta;
    #      include for evidence consistency.
    raise NotImplementedError("see TODO in data.gaussian_log_likelihood")
