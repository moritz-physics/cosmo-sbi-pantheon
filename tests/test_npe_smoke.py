"""Smoke test for cosmo_sbi.inference.npe.

Trains a single NPE on a tiny budget to confirm the API contract holds.
Does not assert anything about posterior quality.
"""

from __future__ import annotations

import torch

from cosmo_sbi.inference.npe import train_npe
from cosmo_sbi.priors import prior_lcdm
from cosmo_sbi.simulator import make_sbi_simulator


def test_train_npe_smoke():
    n_z = 30
    z = torch.linspace(0.01, 1.5, n_z)
    chol = 0.1 * torch.eye(n_z)
    sim = make_sbi_simulator(z, chol, "lcdm")
    prior = prior_lcdm()
    posterior, _ = train_npe(
        sim,
        prior,
        n_sims=500,           # tiny for speed
        flow_kind="maf",
        num_transforms=2,     # tiny
        hidden_features=16,
        seed=0,
    )
    # If we got here, training completed. Sample once to confirm the
    # posterior is queryable.
    x_obs = sim(prior.sample((1,)))
    samples = posterior.sample((20,), x=x_obs[0])
    assert samples.shape[0] == 20
