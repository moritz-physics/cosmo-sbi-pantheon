"""Vectorized luminosity-distance computation for LCDM and wCDM.

The forward map theta -> d_L(z) is the bottleneck in any SBI workflow
for SN cosmology. Naive ``scipy.quad`` + ``np.vectorize`` is a hidden
Python loop and dominates training cost. This module replaces that
with batched cumulative-trapezoid integration on a fixed z-grid,
evaluated in a single vectorized pass over (n_theta, n_z) tensors.

Geometry (flat, open, closed) is handled analytically via the sign of
Omega_k:

    Omega_k > 0 (open):     D_c = c (1+z) sinh(sqrt(Ok) * I) / (H0 sqrt(Ok))
    Omega_k < 0 (closed):   D_c = c (1+z) sin (sqrt(|Ok|) * I) / (H0 sqrt(|Ok|))
    Omega_k = 0 (flat):     D_c = c (1+z) I / H0

where I = integral_0^z 1 / E(z') dz' and E(z) = H(z) / H0.

All public functions accept and return torch tensors so the simulator
composes into a differentiable pipeline if we later want gradient-based
methods. For numpy callers, call .numpy() at the boundary.
"""

from __future__ import annotations

import torch

C_KMS = 299792.458  # speed of light, km/s, exact


def hubble_param(
    z: torch.Tensor,
    Omega_m: torch.Tensor,
    Omega_L: torch.Tensor,
    H0: torch.Tensor,
    w0: torch.Tensor | None = None,
) -> torch.Tensor:
    """H(z) in km/s/Mpc, vectorized over a theta-batch.

    Parameters
    ----------
    z : tensor of shape (n_z,)
        Redshifts.
    Omega_m, Omega_L, H0 : tensors of shape (n_theta,)
        Cosmological parameters.
    w0 : tensor of shape (n_theta,) or None
        Dark-energy equation-of-state parameter. ``None`` means LCDM
        (w fixed at -1).

    Returns
    -------
    H : tensor of shape (n_theta, n_z), units km/s/Mpc.
    """
    # TODO(claude-code): implement.
    # Steps:
    #   1. Broadcast: z -> (1, n_z); params -> (n_theta, 1).
    #   2. Compute Omega_k = 1 - Omega_m - Omega_L.
    #   3. Dark-energy term:
    #        LCDM (w0 is None):  Omega_L
    #        wCDM:               Omega_L * (1+z)**(3*(1+w0))
    #   4. Return H0 * sqrt(matter + curvature + dark_energy).
    # Test: shape (n_theta, n_z); H(0) == H0 to numerical precision.
    raise NotImplementedError("see TODO in cosmology.hubble_param")


def luminosity_distance(
    z_obs: torch.Tensor,
    Omega_m: torch.Tensor,
    Omega_L: torch.Tensor,
    H0: torch.Tensor,
    w0: torch.Tensor | None = None,
    n_grid: int = 1024,
) -> torch.Tensor:
    """Luminosity distance d_L(z) in Gpc, vectorized over theta-batch.

    Method:
        1. Build z-grid linspace(0, z_obs.max() + eps, n_grid).
        2. Compute 1/H on the grid via hubble_param.
        3. Cumulative-trapezoid along the grid -> integral as a
           function of z_grid.
        4. Linearly interpolate integral at z_obs.
        5. Apply geometry-dependent map (sinh / sin / identity) via
           ``torch.where`` (no Python branching).
        6. Multiply by c (1 + z_obs); convert Mpc -> Gpc.

    Parameters
    ----------
    z_obs : tensor of shape (n_z,)
    Omega_m, Omega_L, H0 : tensors of shape (n_theta,)
    w0 : tensor of shape (n_theta,) or None
    n_grid : int
        Trapezoid grid resolution. 1024 is comfortable for Pantheon
        (z up to ~2.3); profile before increasing.

    Returns
    -------
    d_L : tensor of shape (n_theta, n_z), units Gpc.

    Notes
    -----
    Numerical care:
    - sqrt(|Ok|) is undefined at Ok=0; gate the geometry branches with
      torch.where on the sign of Omega_k. Compute all three branches
      and select, rather than branching on the Python side.
    - At Ok=0, the limit sinh(x)/x = 1, so the flat branch and the
      open-branch limit agree; verify in tests.
    """
    # TODO(claude-code): implement per the docstring.
    # The cumulative trapezoid is torch.cumulative_trapezoid; prepend
    # a zero (the integral at z=0 is zero) to align with z_grid.
    # Per-theta linear interpolation at z_obs: use torch.searchsorted
    # on z_grid to find the bracket, then linear-interpolate within.
    raise NotImplementedError("see TODO in cosmology.luminosity_distance")


def distance_modulus(d_L_gpc: torch.Tensor) -> torch.Tensor:
    """Convert luminosity distance in Gpc to distance modulus.

    mu = 5 * log10(d_L [Mpc]) + 25
    """
    d_L_mpc = d_L_gpc * 1000.0
    return 5.0 * torch.log10(d_L_mpc) + 25.0
