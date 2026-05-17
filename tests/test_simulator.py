"""Tests for cosmo_sbi.simulator.

Smoke tests for output shape and noise statistics. Does not require
the real Pantheon+ data — uses synthetic z and covariance.
"""

from __future__ import annotations

import torch

from cosmo_sbi.priors import prior_lcdm, prior_wcdm
from cosmo_sbi.simulator import simulate


def _toy_cov_chol(n: int = 50, sigma: float = 0.1) -> torch.Tensor:
    """Diagonal covariance for testing; Cholesky is just sigma * I."""
    return sigma * torch.eye(n)


def test_simulate_shape_lcdm():
    n_sim, n_z = 8, 50
    z = torch.linspace(0.01, 1.5, n_z)
    chol = _toy_cov_chol(n_z)
    theta = prior_lcdm().sample((n_sim,))
    x = simulate(theta, z_obs=z, cov_chol=chol, model="lcdm")
    assert x.shape == (n_sim, n_z)


def test_simulate_shape_wcdm():
    n_sim, n_z = 8, 50
    z = torch.linspace(0.01, 1.5, n_z)
    chol = _toy_cov_chol(n_z)
    theta = prior_wcdm().sample((n_sim,))
    x = simulate(theta, z_obs=z, cov_chol=chol, model="wcdm")
    assert x.shape == (n_sim, n_z)


def test_simulate_noiseless_is_deterministic():
    """Same theta, add_noise=False -> identical outputs."""
    n_z = 30
    z = torch.linspace(0.01, 1.5, n_z)
    chol = _toy_cov_chol(n_z)
    theta = torch.tensor([[0.3, 0.7, 70.0]])
    x1 = simulate(theta, z_obs=z, cov_chol=chol, model="lcdm", add_noise=False)
    x2 = simulate(theta, z_obs=z, cov_chol=chol, model="lcdm", add_noise=False)
    assert torch.allclose(x1, x2)


def test_simulate_noise_has_expected_scale():
    """With diagonal cov sigma^2 I, simulated noise should have ~sigma std."""
    torch.manual_seed(0)
    n_z = 40
    sigma = 0.1
    z = torch.linspace(0.01, 1.5, n_z)
    chol = _toy_cov_chol(n_z, sigma=sigma)
    theta = torch.tensor([[0.3, 0.7, 70.0]])
    # repeat enough times for a tight std estimate
    n_rep = 2000
    theta_rep = theta.expand(n_rep, -1)
    x = simulate(theta_rep, z_obs=z, cov_chol=chol, model="lcdm")
    x_mean = simulate(theta, z_obs=z, cov_chol=chol, model="lcdm", add_noise=False)
    resid = x - x_mean
    empirical_std = resid.std()
    assert abs(float(empirical_std) - sigma) < 0.02
