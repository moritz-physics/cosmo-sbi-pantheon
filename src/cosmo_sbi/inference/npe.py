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
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from ..utils import set_seed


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
    # Per-member sbi training summaries (training_loss / validation_loss
    # curves), one dict per posterior. Optional with a default so that
    # pickles written before this field was added still load cleanly.
    summaries: list[Any] = field(default_factory=list)


def train_npe(
    simulator,
    prior,
    n_sims: int = 10_000,
    flow_kind: str = "maf",
    num_transforms: int = 5,
    hidden_features: int = 50,
    embedding_hidden: int = 256,
    embedding_out: int = 64,
    use_embedding: bool = True,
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

    embedding_hidden, embedding_out : int
        Hidden and output widths of the embedding network applied to x
        before the flow.
    use_embedding : bool
        If True (default) the observation passes through a small
        feed-forward embedding network before conditioning the flow; if
        False the flow conditions on the raw input directly. Empirically
        the embedding improves SBC calibration even for the 29-bin
        summary, so it is on by default.

    Returns
    -------
    posterior : sbi Posterior object
        Supports .sample(n, x=x_o), .log_prob(theta, x=x_o), etc.
    summary : dict
        sbi training summary (training_loss / validation_loss curves).
        Empty dict if the summary attribute is unavailable.
    """
    # sbi 0.26.1 API path: posterior_nn(embedding_net=...) accepts the
    # embedding network directly; SNPE consumes the returned builder.
    from sbi.inference import SNPE
    from sbi.neural_nets import posterior_nn

    set_seed(seed)

    # Draw the training set first so x_dim can be inferred at runtime
    # (the observation dimension is never hardcoded here).
    theta = prior.sample((n_sims,))
    x = simulator(theta)  # (n_sims, x_dim)
    x_dim = x.shape[-1]

    # Embedding network applied to x before the flow. It was first added
    # to compress a raw 1701-dim observation; for the 29-bin summary an
    # earlier slope-based diagnostic suggested it was unnecessary, but SBC
    # — the calibration test that actually matters — shows the embedding
    # measurably improves calibration. It is therefore kept on by default,
    # with `use_embedding=False` available for the comparison experiment.
    if use_embedding:
        embedding_net = nn.Sequential(
            nn.Linear(x_dim, embedding_hidden),
            nn.ReLU(),
            nn.Linear(embedding_hidden, embedding_out),
            nn.ReLU(),
        )
        print(f"  Embedding net: {x_dim} → {embedding_hidden} → {embedding_out}")
    else:
        embedding_net = nn.Identity()
        print(f"  No embedding; flow conditions directly on the "
              f"{x_dim}-d input.")

    density_estimator_fn = posterior_nn(
        model=flow_kind,
        embedding_net=embedding_net,
        hidden_features=hidden_features,
        num_transforms=num_transforms,
    )

    inference = SNPE(prior=prior, density_estimator=density_estimator_fn)
    inference.append_simulations(theta, x)
    density_estimator = inference.train()
    posterior = inference.build_posterior(density_estimator)

    # Loss curves live on inference._summary in sbi 0.26.1.
    try:
        summary = dict(inference._summary)
    except AttributeError as exc:
        print(f"WARNING: sbi training summary unavailable ({exc}); "
              f"returning empty summary.")
        summary = {}

    return posterior, summary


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
    posteriors: list[Any] = []
    summaries: list[Any] = []
    seeds: list[int] = []
    for i in range(k):
        print(f"Training member {i + 1}/{k}...")
        seed = base_seed + i
        posterior, summary = train_npe(
            simulator,
            prior,
            n_sims=n_sims,
            flow_kind=flow_kind,
            seed=seed,
            **kwargs,
        )
        posteriors.append(posterior)
        summaries.append(summary)
        seeds.append(seed)

    return NPEEnsemble(
        posteriors=posteriors,
        model=model,
        n_sims=n_sims,
        flow_kind=flow_kind,
        seeds=seeds,
        summaries=summaries,
    )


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
    per_member_list = [
        posterior.sample((n_per_member,), x=x_obs)
        for posterior in ensemble.posteriors
    ]
    per_member = torch.stack(per_member_list, dim=0)  # (K, n_per_member, D)
    pooled = per_member.reshape(-1, per_member.shape[-1])  # (K*n_per_member, D)
    return per_member, pooled


def save_ensemble(ensemble: NPEEnsemble, path) -> None:
    """Pickle the ensemble (sbi posteriors pickle cleanly)."""
    with open(path, "wb") as f:
        pickle.dump(ensemble, f)


def load_ensemble(path) -> NPEEnsemble:
    with open(path, "rb") as f:
        return pickle.load(f)
