"""Neural Posterior Estimation.

Trains a conditional normalizing flow q_phi(theta | x) on (theta, x)
pairs drawn from prior x simulator. We use sbi's amortized SNPE_C
(actually single-round NPE, not sequential — the simulator is cheap
enough that amortization across the prior is the right move).

Two entry points:
    * :func:`train_npe` — single flow.
    * :func:`train_npe_ensemble` — K flows with different seeds,
      returned as a list. The spread between ensemble members is the
      flow's epistemic uncertainty (Lakshminarayanan 2017).

Flow choice: MAF (masked autoregressive flow) by default. Simpler and
more debuggable than NSF; sufficient for ~3–4 dim posteriors. Switch to
NSF only if MAF underperforms in calibration.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class NPEEnsemble:
    """A list of trained NPE posteriors plus metadata.

    Attributes
    ----------
    posteriors : list
        Length-K list of sbi posterior objects (DirectPosterior).
    model : str
        "lcdm" or "wcdm".
    n_sims : int
        Number of simulations used to train each member.
    flow_kind : str
        "maf", "nsf", etc.
    seeds : list[int]
        Per-member seed; lets us reproduce any single member.
    """

    posteriors: list[Any]
    model: str
    n_sims: int
    flow_kind: str
    seeds: list[int]


def train_npe(
    simulator,
    prior,
    n_sims: int = 10_000,
    flow_kind: str = "maf",
    num_transforms: int = 5,
    hidden_features: int = 50,
    seed: int = 0,
):
    """Train a single NPE flow.

    Parameters
    ----------
    simulator : Callable[[Tensor], Tensor]
        From :func:`cosmo_sbi.simulator.make_sbi_simulator`.
    prior : torch.distributions.Distribution
        From :mod:`cosmo_sbi.priors`.
    n_sims : int
        Number of (theta, x) pairs to draw.
    flow_kind : {"maf", "nsf"}
        Normalizing-flow architecture.
    num_transforms : int
    hidden_features : int
    seed : int

    Returns
    -------
    posterior : sbi Posterior object
        Supports .sample(n, x=x_o), .log_prob(theta, x=x_o), etc.
    """
    # TODO(claude-code): implement.
    # Steps:
    #   1. utils.set_seed(seed).
    #   2. from sbi.inference import SNPE
    #      from sbi.utils import posterior_nn
    #   3. density_estimator = posterior_nn(model=flow_kind,
    #         hidden_features=hidden_features, num_transforms=num_transforms)
    #   4. inference = SNPE(prior=prior, density_estimator=density_estimator)
    #   5. theta = prior.sample((n_sims,))
    #      x = simulator(theta)
    #      inference.append_simulations(theta, x)
    #   6. density_estimator = inference.train()
    #   7. posterior = inference.build_posterior(density_estimator)
    #   8. return posterior.
    # Note: sbi's API has had small renames across versions. Pin sbi>=0.23
    # in pyproject.toml and treat its docs as the source of truth.
    raise NotImplementedError("see TODO in npe.train_npe")


def train_npe_ensemble(
    simulator,
    prior,
    model: str,
    n_sims: int = 10_000,
    k: int = 5,
    flow_kind: str = "maf",
    base_seed: int = 0,
    **kwargs,
) -> NPEEnsemble:
    """Train K independent NPEs with different seeds.

    Each member sees its own simulation draw and its own flow
    initialisation. Members are NOT trained jointly; ensembling is
    purely at inference time.

    Cost is linear in K. K=5 is the practical default; K=10 if we have
    time and want narrower error bars on the epistemic-uncertainty
    estimate.

    Returns
    -------
    NPEEnsemble
    """
    # TODO(claude-code): loop train_npe with seeds [base_seed,
    # base_seed+1, ..., base_seed+K-1] and collect into NPEEnsemble.
    raise NotImplementedError("see TODO in npe.train_npe_ensemble")


def sample_ensemble(
    ensemble: NPEEnsemble,
    x_obs: torch.Tensor,
    n_per_member: int = 2000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample from each ensemble member and from the pooled ensemble.

    Returns
    -------
    per_member : tensor (K, n_per_member, D)
    pooled : tensor (K * n_per_member, D)
        Equal-weight mixture over members; this is the headline
        ensemble posterior. The per-member tensor lets us quantify
        member-to-member disagreement (epistemic uncertainty).
    """
    # TODO(claude-code): for each posterior in ensemble.posteriors,
    # call .sample((n_per_member,), x=x_obs). Stack and concatenate.
    raise NotImplementedError("see TODO in npe.sample_ensemble")


def save_ensemble(ensemble: NPEEnsemble, path) -> None:
    """Pickle the ensemble (sbi posteriors pickle cleanly)."""
    with open(path, "wb") as f:
        pickle.dump(ensemble, f)


def load_ensemble(path) -> NPEEnsemble:
    with open(path, "rb") as f:
        return pickle.load(f)
