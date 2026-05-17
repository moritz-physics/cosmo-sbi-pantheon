"""Binned summary statistic for the Hubble diagram.

The raw Pantheon+ observation is a 1701-dimensional vector of distance
moduli. Conditioning an NPE flow directly on 1701 numbers with a 10k
simulation budget overwhelms the embedding network: it learns the
dominant H0 offset but not the Omega_m/Omega_Lambda shape degeneracy,
producing a posterior biased relative to the MCMC reference.

The fix here is a low-dimensional summary: an inverse-variance-weighted
mean distance modulus in each of n_bins log-spaced redshift bins. The
flow then conditions on n_bins (default 30) numbers instead of 1701.
The binned Hubble diagram still carries the cosmological information
(the shape of mu vs z), just without the per-SN noise the flow cannot
exploit anyway.
"""

from __future__ import annotations

import numpy as np
import torch


def compute_bin_edges(
    z_min: float, z_max: float, n_bins: int = 30
) -> np.ndarray:
    """Log-spaced bin edges from z_min to z_max.

    Parameters
    ----------
    z_min, z_max : float
        Redshift range to span.
    n_bins : int
        Number of bins.

    Returns
    -------
    edges : np.ndarray of shape (n_bins + 1,)
        Log-spaced edges; ``edges[0] == z_min``, ``edges[-1] == z_max``.
    """
    return np.logspace(np.log10(z_min), np.log10(z_max), n_bins + 1)


def bin_hubble_diagram(
    z: torch.Tensor,
    mu: torch.Tensor,
    mu_var: torch.Tensor,
    bin_edges: torch.Tensor,
) -> torch.Tensor:
    """Inverse-variance-weighted mean distance modulus per redshift bin.

    Parameters
    ----------
    z : tensor (N,)
        Observed redshifts.
    mu : tensor (N,) or (n_sim, N)
        Distance moduli; batched over the leading dimension if 2-D.
    mu_var : tensor (N,)
        Diagonal variance per SN (``mu_err_diag ** 2``). The diagonal is
        used deliberately: propagating the full stat+sys covariance into
        per-bin weighted means is awkward, and for log-spaced bins the
        off-diagonal terms are small compared to the within-bin scatter.
        This is an approximation of the *summary*, not of the likelihood
        — the MCMC reference still uses the full covariance.
    bin_edges : tensor (n_bins + 1,)
        Bin edges from :func:`compute_bin_edges`.

    Returns
    -------
    mu_binned : tensor (n_bins,) or (n_sim, n_bins)
        Weighted-mean mu per bin. Bins with no SNe get 0.0 (callers
        should drop them using ``occupied_mask`` rather than feed the
        zero sentinel to a flow).
    occupied_mask : tensor (n_bins,) of bool
        True for bins containing at least one SN. Depends only on
        ``z`` and ``bin_edges``, not on ``mu``.
    """
    n_bins = bin_edges.shape[0] - 1
    weights = 1.0 / mu_var  # (N,)

    binned = []
    occupied = []
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        # Last bin is closed on the right so z == z_max is not dropped.
        if b == n_bins - 1:
            mask = (z >= lo) & (z <= hi)
        else:
            mask = (z >= lo) & (z < hi)
        w_masked = weights * mask  # (N,), zero outside the bin
        num = (w_masked * mu).sum(-1)  # (...) — broadcasts over n_sim
        den = w_masked.sum()  # scalar
        # torch.where guards the empty-bin division (no try/except).
        safe_den = torch.where(den > 0, den, torch.ones_like(den))
        val = torch.where(den > 0, num / safe_den, torch.zeros_like(num))
        binned.append(val)
        occupied.append(den > 0)

    mu_binned = torch.stack(binned, dim=-1)  # (..., n_bins)
    occupied_mask = torch.stack(occupied)  # (n_bins,) bool
    return mu_binned, occupied_mask


def make_summary_fn(
    z: torch.Tensor,
    mu_var: torch.Tensor,
    mu_obs: torch.Tensor,
    n_bins: int = 30,
):
    """Build a closure mapping a raw observation to its binned summary.

    Bin edges are computed once from ``z.min()`` / ``z.max()``. Empty
    bins (no SNe) are dropped entirely rather than zero-filled: a
    constant zero feature carries no information and trips sbi's
    z-scoring "constant feature" warning. The returned closure maps any
    ``mu`` of shape (n_sim, N) to (n_sim, n_occupied).

    Parameters
    ----------
    z : tensor (N,)
        Observed redshifts.
    mu_var : tensor (N,)
        Diagonal variance per SN.
    mu_obs : tensor (N,)
        Observed distance moduli. Only used to evaluate the occupied-bin
        mask once at build time; the mask depends solely on ``z`` and the
        bin edges, so any ``mu`` would give the same mask.
    n_bins : int
        Number of redshift bins before dropping empty ones.

    Returns
    -------
    summary_fn : Callable[[torch.Tensor], torch.Tensor]
    """
    edges_np = compute_bin_edges(float(z.min()), float(z.max()), n_bins)
    bin_edges = torch.tensor(edges_np, dtype=z.dtype, device=z.device)

    _, mask = bin_hubble_diagram(z, mu_obs, mu_var, bin_edges)
    print(f"Summary dimensionality: {int(mask.sum())} bins (of {n_bins})")

    def summary_fn(mu: torch.Tensor) -> torch.Tensor:
        mu_binned, _ = bin_hubble_diagram(z, mu, mu_var, bin_edges)
        return mu_binned[..., mask]  # drop empty bins

    return summary_fn


if __name__ == "__main__":
    # Sanity check: bin the observed Pantheon+ Hubble diagram and confirm
    # the binned summary is physically sensible before any NPE training.
    import matplotlib.pyplot as plt

    from cosmo_sbi.data import load_pantheon
    from cosmo_sbi.utils import RESULTS_DIR

    data = load_pantheon()
    n_bins = 30
    edges = compute_bin_edges(float(data.z.min()), float(data.z.max()), n_bins)
    centres = np.sqrt(edges[:-1] * edges[1:])  # geometric bin centres
    edges_t = torch.tensor(edges, dtype=torch.float32)

    summary_fn = make_summary_fn(data.z, data.mu_err_diag ** 2, data.mu,
                                 n_bins=n_bins)
    mu_binned = summary_fn(data.mu.unsqueeze(0))[0].numpy()  # occupied bins only

    # Occupied-bin centres, so the printed/plotted arrays line up.
    _, occ = bin_hubble_diagram(data.z, data.mu, data.mu_err_diag ** 2, edges_t)
    occ = occ.numpy()
    centres_occ = centres[occ]

    print(f"{'bin':>4}  {'z_centre':>10}  {'mu_binned':>10}")
    for i in range(len(mu_binned)):
        print(f"{i:>4}  {centres_occ[i]:>10.5f}  {mu_binned[i]:>10.4f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(data.z.numpy(), data.mu.numpy(), s=3, alpha=0.2,
               color="grey", label="raw Pantheon+")
    ax.plot(centres_occ, mu_binned, "o-", color="C1",
            label=f"{len(mu_binned)}-bin summary")
    ax.set_xscale("log")
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("Distance modulus μ")
    ax.set_title("Binned Hubble-diagram summary — sanity check")
    ax.legend()
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "summaries_sanity_check.png"
    fig.savefig(out)
    print(f"\nSaved sanity-check plot to {out}")
