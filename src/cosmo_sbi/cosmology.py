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
    z_row = z.reshape(1, -1)  # (1, n_z)
    Om = Omega_m.reshape(-1, 1)  # (n_theta, 1)
    OL = Omega_L.reshape(-1, 1)
    H0c = H0.reshape(-1, 1)
    Ok = 1.0 - Om - OL

    one_plus_z = 1.0 + z_row
    matter = Om * one_plus_z**3
    curvature = Ok * one_plus_z**2
    if w0 is None:
        dark = OL.expand(-1, z_row.shape[1])
    else:
        w0c = w0.reshape(-1, 1)
        dark = OL * one_plus_z ** (3.0 * (1.0 + w0c))

    return H0c * torch.sqrt(matter + curvature + dark)


def luminosity_distance(
    z_obs: torch.Tensor,
    Omega_m: torch.Tensor,
    Omega_L: torch.Tensor,
    H0: torch.Tensor,
    w0: torch.Tensor | None = None,
    n_grid: int = 4096,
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
        Trapezoid grid resolution. Default 4096: Pantheon+'s lowest
        redshift (z ~ 0.0012) sits inside the first grid bin, and a
        coarser grid (e.g. 1024) makes the linear interpolation of the
        comoving integral there carry ~4e-4 relative error. 4096 keeps
        the whole grid under ~2e-5; profile before changing.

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
    # 1. Fixed z-grid spanning [0, z_obs.max()]. The small pad keeps the
    #    top observed redshift strictly inside the interpolation bracket.
    z_max = float(z_obs.max()) + 1e-6
    z_grid = torch.linspace(
        0.0, z_max, n_grid, dtype=z_obs.dtype, device=z_obs.device
    )

    # 2. & 3. integral I(z) = H0 * cumulative-trapezoid of 1/H over the grid.
    #    (H = H0 * E, so H0 * integral(1/H) = integral(1/E) = I, dimensionless.)
    H_grid = hubble_param(z_grid, Omega_m, Omega_L, H0, w0)  # (n_theta, n_grid)
    inv_H = 1.0 / H_grid
    cum = torch.cumulative_trapezoid(inv_H, z_grid, dim=1)  # (n_theta, n_grid-1)
    zeros = torch.zeros(cum.shape[0], 1, dtype=cum.dtype, device=cum.device)
    integral = H0.reshape(-1, 1) * torch.cat([zeros, cum], dim=1)  # (n_theta, n_grid)

    # 4. Per-theta linear interpolation of I at z_obs.
    idx_hi = torch.searchsorted(z_grid, z_obs).clamp(1, n_grid - 1)
    idx_lo = idx_hi - 1
    z_lo = z_grid[idx_lo]  # (n_z,)
    z_hi = z_grid[idx_hi]
    weight = ((z_obs - z_lo) / (z_hi - z_lo)).reshape(1, -1)  # (1, n_z)
    I_lo = integral[:, idx_lo]  # (n_theta, n_z)
    I_hi = integral[:, idx_hi]
    I = I_lo + weight * (I_hi - I_lo)  # (n_theta, n_z)

    # 5. Geometry-dependent comoving map, branch-free via torch.where.
    Ok = (1.0 - Omega_m - Omega_L).reshape(-1, 1)  # (n_theta, 1)
    # Safe sqrt: replace Ok=0 by 1 so sinh/sin branches never see 0/0;
    # the flat branch is selected there anyway.
    abs_Ok = torch.abs(Ok)
    sqrt_Ok = torch.sqrt(torch.where(abs_Ok > 0, abs_Ok, torch.ones_like(abs_Ok)))
    open_branch = torch.sinh(sqrt_Ok * I) / sqrt_Ok
    closed_branch = torch.sin(sqrt_Ok * I) / sqrt_Ok
    comov = torch.where(
        Ok > 0,
        open_branch,
        torch.where(Ok < 0, closed_branch, I),
    )

    # 6. d_L = c (1+z) comov / H0, in Mpc; convert to Gpc.
    d_L_mpc = C_KMS * (1.0 + z_obs).reshape(1, -1) * comov / H0.reshape(-1, 1)
    return d_L_mpc / 1000.0


def distance_modulus(d_L_gpc: torch.Tensor) -> torch.Tensor:
    """Convert luminosity distance in Gpc to distance modulus.

    mu = 5 * log10(d_L [Mpc]) + 25
    """
    d_L_mpc = d_L_gpc * 1000.0
    return 5.0 * torch.log10(d_L_mpc) + 25.0
