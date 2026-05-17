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
    # TODO(claude-code): implement.
    # Steps:
    #   1. Unpack theta columns; build w0=None for LCDM, theta[:,3] for wCDM.
    #   2. Call luminosity_distance(...) -> (n_sim, N) in Gpc.
    #   3. distance_modulus(...) -> (n_sim, N) in mag.
    #   4. If add_noise:
    #        eps_white = torch.randn(n_sim, N)
    #        eps = eps_white @ cov_chol.T      # broadcast-safe correlated noise
    #        mu_obs_sim = mu_model + eps
    #      else:
    #        mu_obs_sim = mu_model
    #   5. Return mu_obs_sim.
    # Care: torch.randn must respect the global seed; do not seed inside this
    # function — the caller controls reproducibility.
    raise NotImplementedError("see TODO in simulator.simulate")


def make_sbi_simulator(z_obs: torch.Tensor, cov_chol: torch.Tensor, model: str):
    """Return a one-argument simulator suitable for sbi's training loop.

    sbi expects a callable theta -> x; this wraps :func:`simulate` so
    that z_obs and cov_chol are bound and only theta is the argument.

    Parameters
    ----------
    z_obs, cov_chol, model : see :func:`simulate`.

    Returns
    -------
    sim : Callable[[torch.Tensor], torch.Tensor]
        Maps theta of shape (n_sim, D) to x of shape (n_sim, N).
    """

    def sim(theta: torch.Tensor) -> torch.Tensor:
        return simulate(theta, z_obs=z_obs, cov_chol=cov_chol, model=model, add_noise=True)

    return sim
