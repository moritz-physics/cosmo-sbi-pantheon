"""Forward simulator: cosmological parameters -> mock Pantheon-shaped observation.

This is what NPE trains on. Each call:
    1. Computes the model distance moduli mu_model(theta, z_obs).
    2. Draws Gaussian noise epsilon ~ N(0, C) using the cached Cholesky.
    3. Returns mu_model + epsilon.

The simulator returns full distance-modulus vectors of length N (=1701),
matching what NPE will condition on when it sees the actual Pantheon+
data. Variable-length inputs would require a different conditioning
architecture (DeepSets, transformer); we stick to fixed-length here.
"""

from __future__ import annotations

import torch

from .cosmology import distance_modulus, luminosity_distance


def simulate(
    theta: torch.Tensor,
    z_obs: torch.Tensor,
    cov_chol: torch.Tensor,
    model: str,
    add_noise: bool = True,
) -> torch.Tensor:
    """Forward-simulate a Pantheon+-shaped mock observation.

    Parameters
    ----------
    theta : tensor (n_sim, D)
        Parameter samples. D=3 for LCDM, D=4 for wCDM.
    z_obs : tensor (N,)
        Observation redshifts (the actual Pantheon+ zHD vector).
    cov_chol : tensor (N, N)
        Lower-triangular Cholesky of the data covariance, used to draw
        correlated noise.
    model : {"lcdm", "wcdm"}
    add_noise : bool
        If False, return the noiseless model curve. Useful for
        validation and posterior predictive plotting.

    Returns
    -------
    mu_obs_sim : tensor (n_sim, N)
        Simulated distance-modulus vectors.
    """
    # 1. Unpack parameter columns; w0 is None for LCDM.
    Omega_m = theta[:, 0]
    Omega_L = theta[:, 1]
    H0 = theta[:, 2]
    if model == "lcdm":
        w0 = None
    elif model == "wcdm":
        w0 = theta[:, 3]
    else:
        raise ValueError(f"unknown model {model!r}; expected 'lcdm' or 'wcdm'")

    # 2.-3. Forward map: theta -> d_L (Gpc) -> distance modulus (mag).
    d_L = luminosity_distance(z_obs, Omega_m, Omega_L, H0, w0)  # (n_sim, N)
    mu_model = distance_modulus(d_L)  # (n_sim, N)

    if not add_noise:
        return mu_model

    # 4. Correlated Gaussian noise with covariance C = L L.T.
    #    Caller owns the seed; do not seed here.
    n_sim, n = mu_model.shape
    eps_white = torch.randn(n_sim, n, dtype=mu_model.dtype, device=mu_model.device)
    eps = eps_white @ cov_chol.T
    return mu_model + eps


def make_sbi_simulator(
    z_obs: torch.Tensor,
    cov_chol: torch.Tensor,
    model: str,
    summary_fn=None,
):
    """Return a one-argument simulator suitable for sbi's training loop.

    sbi expects a callable theta -> x; this wraps :func:`simulate` so
    that z_obs and cov_chol are bound and only theta is the argument.

    Parameters
    ----------
    z_obs, cov_chol, model : see :func:`simulate`.
    summary_fn : Callable[[torch.Tensor], torch.Tensor] or None
        Optional summary statistic applied to the simulated observation
        before it is returned (e.g. a binned Hubble diagram). If None,
        the raw length-N observation is returned unchanged.

    Returns
    -------
    sim : Callable[[torch.Tensor], torch.Tensor]
        Maps theta of shape (n_sim, D) to x of shape (n_sim, N), or
        (n_sim, n_summary) when ``summary_fn`` is given.
    """

    def sim(theta: torch.Tensor) -> torch.Tensor:
        x = simulate(theta, z_obs=z_obs, cov_chol=cov_chol, model=model, add_noise=True)
        if summary_fn is not None:
            x = summary_fn(x)
        return x

    return sim
