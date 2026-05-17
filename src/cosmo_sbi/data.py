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

CATALOG_FILENAME = "PantheonData.txt"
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
    catalog_path = data_dir / CATALOG_FILENAME
    cov_path = data_dir / COVARIANCE_FILENAME

    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Pantheon+ catalog not found at {catalog_path}. "
            f"See data/README.md for download instructions."
        )
    if not cov_path.exists():
        raise FileNotFoundError(
            f"Pantheon+ covariance not found at {cov_path}. "
            f"See data/README.md for download instructions."
        )

    # 1. Catalog: whitespace-delimited, header row first.
    df = pd.read_csv(catalog_path, sep=r"\s+")
    z = torch.tensor(df["zHD"].to_numpy(), dtype=torch.float32)
    mu = torch.tensor(df["MU_SH0ES"].to_numpy(), dtype=torch.float32)
    mu_err_diag = torch.tensor(
        df["MU_SH0ES_ERR_DIAG"].to_numpy(), dtype=torch.float32
    )

    # 2. Covariance: first line is N, then N*N floats one per line,
    #    row-major. Expected wall-clock: a few seconds for N=1701.
    with cov_path.open() as fh:
        n_cov = int(fh.readline())
    flat = np.loadtxt(cov_path, skiprows=1)
    if flat.size != n_cov * n_cov:
        raise ValueError(
            f"Covariance file {cov_path} declares N={n_cov} but contains "
            f"{flat.size} entries (expected {n_cov * n_cov})."
        )
    cov = torch.tensor(flat.reshape(n_cov, n_cov), dtype=torch.float32)

    # Validation — raise loudly, no silent fixups.
    if n_cov != z.shape[0]:
        raise ValueError(
            f"Covariance dimension N={n_cov} does not match catalog "
            f"length {z.shape[0]}."
        )
    asym = (cov - cov.T).abs().max()
    assert asym < 1e-6, f"Covariance not symmetric: max|C - C.T| = {asym:.2e}"

    # 3. Cholesky factor — its success IS the PSD check.
    try:
        cov_chol = torch.linalg.cholesky(cov)
    except torch.linalg.LinAlgError as exc:
        raise torch.linalg.LinAlgError(
            f"Covariance matrix from {cov_path} is not positive-definite: "
            f"Cholesky factorisation failed ({exc})."
        ) from exc

    return PantheonData(
        z=z, mu=mu, mu_err_diag=mu_err_diag, cov=cov, cov_chol=cov_chol
    )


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
    import math

    # 1. Residual; broadcasts over any leading dims of mu_model.
    r = mu_obs - mu_model  # (..., N)
    n = r.shape[-1]
    lead = r.shape[:-1]

    # 2. Solve L y = r per row. solve_triangular wants a 2-D RHS.
    flat = r.reshape(-1, n)  # (M, N)
    y = torch.linalg.solve_triangular(
        cov_chol, flat.transpose(-1, -2), upper=False
    ).transpose(-1, -2)  # (M, N); r.T C_inv r == sum(y**2)

    quad = (y**2).sum(-1)  # (M,)

    # 3. Constant terms: log|C|^(1/2) = sum log(diag L); Gaussian norm.
    log_det_half = cov_chol.diagonal().log().sum()
    const = 0.5 * n * math.log(2.0 * math.pi)

    log_L = -0.5 * quad - log_det_half - const  # (M,)
    return log_L.reshape(lead)
