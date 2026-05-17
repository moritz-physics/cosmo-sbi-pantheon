"""03_train_npe.py — train NPE deep ensembles for LCDM and wCDM.

K independent flows per model, each on a fresh draw of n_sims
(theta, x) pairs with a distinct seed. Stored as a single NPEEnsemble
pickle per model.

The flow conditions on a 30-bin inverse-variance-weighted summary of
the Hubble diagram, not the raw 1701-dim observation: the raw vector
overwhelmed a 10k simulation budget and produced a posterior biased in
the Omega_m/Omega_Lambda sector. See cosmo_sbi.summaries.

Default K=5, n_sims=10_000, n_bins=30.

Outputs, per model:
    results/03_npe_{model}_ensemble.pkl
    results/03_loss_curves_{model}.png
    results/03_ensemble_posterior_{model}.png
    results/03_prior_vs_posterior_{model}.png
    results/03_post_predictive_npe_{model}.png
    results/03_ensemble_spread_{model}.png
    results/03_binned_summary_{model}.png
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import sbi
import torch
from scipy.stats import gaussian_kde

from cosmo_sbi.data import load_pantheon
from cosmo_sbi.inference.mcmc import load_mcmc
from cosmo_sbi.inference.npe import (
    sample_ensemble,
    save_ensemble,
    train_npe_ensemble,
)
from cosmo_sbi.priors import (
    PARAM_NAMES_LCDM,
    PARAM_NAMES_WCDM,
    PRIOR_HIGH_LCDM,
    PRIOR_HIGH_WCDM,
    PRIOR_LOW_LCDM,
    PRIOR_LOW_WCDM,
    prior_lcdm,
    prior_wcdm,
)
from cosmo_sbi.simulator import make_sbi_simulator, simulate
from cosmo_sbi.summaries import bin_hubble_diagram, compute_bin_edges, make_summary_fn
from cosmo_sbi.utils import RESULTS_DIR, set_seed

N_SIMS = 10_000
K = 5
N_BINS = 30


def _mu_model(theta: np.ndarray, z_obs: torch.Tensor, model: str) -> np.ndarray:
    """Noise-free model distance moduli for a batch of thetas; (n, N)."""
    from cosmo_sbi.cosmology import distance_modulus, luminosity_distance

    theta_t = torch.tensor(np.atleast_2d(theta), dtype=torch.float32)
    Omega_m, Omega_L, H0 = theta_t[:, :3].unbind(-1)
    w0 = theta_t[:, 3] if model == "wcdm" else None
    d_L = luminosity_distance(z_obs, Omega_m, Omega_L, H0, w0)
    return distance_modulus(d_L).numpy()


def _kde_curve(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return gaussian_kde(samples)(grid)


def _plot_loss_curves(ensemble, model, path):
    """Figure 1: training / validation loss per epoch, one line per member."""
    fig, (ax_t, ax_v) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    summaries = ensemble.summaries
    have_curves = summaries and all(s.get("training_loss") for s in summaries)
    if not have_curves:
        for ax in (ax_t, ax_v):
            ax.text(0.5, 0.5, "Loss curves unavailable (sbi API)",
                    ha="center", va="center", transform=ax.transAxes)
        fig.savefig(path)
        plt.close(fig)
        return

    cmap = plt.get_cmap("viridis")
    for key, ax, label in (
        ("training_loss", ax_t, "Training loss"),
        ("validation_loss", ax_v, "Validation loss"),
    ):
        curves = [np.asarray(s[key], dtype=float) for s in summaries]
        for i, c in enumerate(curves):
            ax.plot(np.arange(len(c)), c, color=cmap(i / max(K - 1, 1)),
                    alpha=0.4, lw=1.0)
        min_len = min(len(c) for c in curves)
        mean_curve = np.mean([c[:min_len] for c in curves], axis=0)
        ax.plot(np.arange(min_len), mean_curve, color="k", lw=2.0,
                label="member mean")
        ax.set_ylabel(label)
        ax.legend()
    ax_v.set_xlabel("Epoch")
    fig.suptitle(f"NPE training loss — {model}")
    fig.savefig(path)
    plt.close(fig)


def _plot_ensemble_posterior(per_member, pooled, names, model, path):
    """Figure 2: per-member and pooled posterior KDEs, one panel per param."""
    per_member = per_member.numpy()
    pooled = pooled.numpy()
    D = pooled.shape[1]
    fig, axes = plt.subplots(1, D, figsize=(4 * D, 3.5))
    axes = np.atleast_1d(axes)
    for d in range(D):
        ax = axes[d]
        grid = np.linspace(pooled[:, d].min(), pooled[:, d].max(), 200)
        for k in range(per_member.shape[0]):
            ax.plot(grid, _kde_curve(per_member[k, :, d], grid),
                    color="C0", alpha=0.4, lw=1.0)
        ax.plot(grid, _kde_curve(pooled[:, d], grid), color="k", lw=2.0,
                label="pooled")
        ax.set_xlabel(names[d])
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.suptitle(f"NPE ensemble posterior — {model}")
    fig.savefig(path)
    plt.close(fig)


def _plot_prior_vs_posterior(pooled, mcmc_samples, names, low, high, model, path):
    """Figure 3: prior band, pooled NPE posterior, MCMC posterior."""
    pooled = pooled.numpy()
    D = pooled.shape[1]
    fig, axes = plt.subplots(1, D, figsize=(4 * D, 3.5))
    axes = np.atleast_1d(axes)
    for d in range(D):
        ax = axes[d]
        grid = np.linspace(low[d], high[d], 200)
        npe_kde = _kde_curve(pooled[:, d], grid)
        mcmc_kde = _kde_curve(mcmc_samples[:, d], grid)
        ymax = max(npe_kde.max(), mcmc_kde.max())
        ax.axvspan(low[d], high[d], color="grey", alpha=0.15, label="prior")
        ax.fill_between(grid, npe_kde, color="C0", alpha=0.4, label="NPE (pooled)")
        ax.plot(grid, mcmc_kde, color="C1", lw=2.0, label="MCMC")
        ax.set_ylim(0, 1.15 * ymax)
        ax.set_xlabel(names[d])
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.suptitle(f"Prior vs NPE vs MCMC — {model}")
    fig.savefig(path)
    plt.close(fig)


def _plot_post_predictive(pooled, data, model, order, path):
    """Figure 4: noise-free posterior predictive from the NPE posterior."""
    z_np = data.z.numpy()
    mu_np = data.mu.numpy()
    err = data.mu_err_diag.numpy()
    zo = z_np[order]

    rng = np.random.default_rng(0)
    idx = rng.choice(pooled.shape[0], size=300, replace=False)
    curves = simulate(pooled[idx], z_obs=data.z, cov_chol=data.cov_chol,
                      model=model, add_noise=False).numpy()
    lo, med, hi = np.percentile(curves, [16, 50, 84], axis=0)

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax0.errorbar(z_np, mu_np, yerr=err, fmt=".", ms=4, alpha=0.5,
                 color="grey", label="Pantheon+ data", zorder=1)
    ax0.fill_between(zo, lo[order], hi[order], color="C0", alpha=0.3,
                     label="68% NPE posterior predictive", zorder=2)
    ax0.plot(zo, med[order], color="C0", lw=1.5, label="NPE median", zorder=3)
    ax0.set_xscale("log")
    ax0.set_ylabel("Distance modulus μ")
    ax0.set_title(f"NPE posterior predictive (noise-free) — {model}")
    ax0.legend()

    resid = mu_np - med
    ax1.errorbar(z_np, resid, yerr=err, fmt=".", ms=4, alpha=0.5, color="grey")
    ax1.axhline(0.0, color="grey", ls="--", lw=1.0)
    ax1.set_xscale("log")
    ax1.set_xlabel("Redshift z")
    ax1.set_ylabel("Residual (mag)")
    fig.savefig(path)
    plt.close(fig)


def _kde_contour(ax, x, y, color):
    """Draw 2-D KDE contour lines of (x, y) on `ax`."""
    kde = gaussian_kde(np.vstack([x, y]))
    xg = np.linspace(x.min(), x.max(), 80)
    yg = np.linspace(y.min(), y.max(), 80)
    XX, YY = np.meshgrid(xg, yg)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    ax.contour(XX, YY, ZZ, levels=4, colors=color, linewidths=1.0)


def _plot_ensemble_spread(per_member, mcmc_samples, names, model, path):
    """Figure 5: per-member posterior means vs the MCMC reference contour."""
    means = per_member.numpy().mean(axis=1)  # (K, D)
    pairs = [(0, 1)]
    if model == "wcdm":
        pairs.append((3, 1))  # w0 vs Omega_Lambda

    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (a, b) in zip(axes, pairs):
        _kde_contour(ax, mcmc_samples[:, a], mcmc_samples[:, b], "C1")
        ax.scatter(means[:, a], means[:, b], c=range(len(means)),
                   cmap="viridis", s=80, zorder=3, edgecolor="k",
                   label="ensemble member means")
        ax.set_xlabel(names[a])
        ax.set_ylabel(names[b])
        ax.legend(fontsize=8)
    fig.suptitle(f"Ensemble spread vs MCMC contour — {model}")
    fig.savefig(path)
    plt.close(fig)


def _plot_binned_summary(data, mcmc_samples, model, edges, centres, path):
    """Figure 6: the 30-bin summary the flow sees, vs raw data and model."""
    mu_var = data.mu_err_diag ** 2
    edges_t = torch.tensor(edges, dtype=torch.float32)

    # Binned observed summary and per-bin error = 1/sqrt(sum of weights).
    mu_binned, occ = bin_hubble_diagram(data.z, data.mu, mu_var, edges_t)
    mu_binned = mu_binned.numpy()
    occ = occ.numpy()
    weights = (1.0 / mu_var)
    n_bins = len(centres)
    bin_err = np.empty(n_bins)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (data.z >= lo) & (data.z <= hi)
        else:
            mask = (data.z >= lo) & (data.z < hi)
        w_sum = float(weights[mask].sum())
        bin_err[b] = 1.0 / np.sqrt(w_sum) if w_sum > 0 else np.nan

    # Model curve at the MCMC posterior mean, binned the same way.
    mcmc_mean = mcmc_samples.mean(axis=0)
    mu_curve = torch.tensor(_mu_model(mcmc_mean, data.z, model)[0],
                            dtype=torch.float32)
    mu_curve_binned, _ = bin_hubble_diagram(data.z, mu_curve, mu_var, edges_t)
    mu_curve_binned = mu_curve_binned.numpy()

    # Drop empty bins so the figure shows only what the flow conditions on.
    centres = centres[occ]
    mu_binned = mu_binned[occ]
    bin_err = bin_err[occ]
    mu_curve_binned = mu_curve_binned[occ]

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax0.scatter(data.z.numpy(), data.mu.numpy(), s=3, alpha=0.3,
                color="grey", label="raw Pantheon+ data")
    ax0.errorbar(centres, mu_binned, yerr=bin_err, fmt="o-", color="C1",
                 ms=5, capsize=3, label=f"{n_bins}-bin summary")
    ax0.set_xscale("log")
    ax0.set_ylabel("Distance modulus μ")
    ax0.set_title(f"Binned Hubble-diagram summary — {model}")
    ax0.legend()

    resid = mu_binned - mu_curve_binned
    ax1.errorbar(centres, resid, yerr=bin_err, fmt="o", color="C1",
                 ms=5, capsize=3)
    ax1.axhline(0.0, color="grey", ls="--", lw=1.0)
    ax1.set_xscale("log")
    ax1.set_xlabel("Redshift z")
    ax1.set_ylabel("summary − model (mag)")
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    print(f"sbi version: {sbi.__version__}")
    print("API path: posterior_nn(embedding_net=...) + SNPE (sbi 0.26.1)\n")
    set_seed(0)
    data = load_pantheon()
    print(f"Loaded {data.n} Pantheon+ SNe.")
    RESULTS_DIR.mkdir(exist_ok=True)
    order = np.argsort(data.z.numpy())

    # Binned summary: the flow conditions on N_BINS numbers, not 1701.
    summary_fn = make_summary_fn(data.z, data.mu_err_diag ** 2, data.mu,
                                 n_bins=N_BINS)
    x_obs_summary = summary_fn(data.mu.unsqueeze(0))  # (1, N_BINS)
    print(f"Summary dim: {x_obs_summary.shape[-1]}\n")

    edges = compute_bin_edges(float(data.z.min()), float(data.z.max()), N_BINS)
    centres = np.sqrt(edges[:-1] * edges[1:])

    configs = {
        "lcdm": (prior_lcdm(), PARAM_NAMES_LCDM,
                 PRIOR_LOW_LCDM.numpy(), PRIOR_HIGH_LCDM.numpy()),
        "wcdm": (prior_wcdm(), PARAM_NAMES_WCDM,
                 PRIOR_LOW_WCDM.numpy(), PRIOR_HIGH_WCDM.numpy()),
    }

    for model, (prior, names, low, high) in configs.items():
        print(f"=== {model.upper()} ===")
        sim = make_sbi_simulator(data.z, data.cov_chol, model,
                                 summary_fn=summary_fn)

        t0 = time.perf_counter()
        ensemble = train_npe_ensemble(
            sim, prior, model, n_sims=N_SIMS, k=K, flow_kind="maf", base_seed=0,
        )
        total = time.perf_counter() - t0
        print(f"  total wall-clock: {total:.1f} s "
              f"({total / K:.1f} s/member avg)\n")

        save_ensemble(ensemble, RESULTS_DIR / f"03_npe_{model}_ensemble.pkl")

        # Posterior sampling conditions on the binned observed summary.
        per_member, pooled = sample_ensemble(
            ensemble, x_obs_summary[0], n_per_member=2000
        )
        mcmc = load_mcmc(RESULTS_DIR / f"02_mcmc_{model}_chain.npz")

        _plot_loss_curves(ensemble, model,
                          RESULTS_DIR / f"03_loss_curves_{model}.png")
        _plot_ensemble_posterior(per_member, pooled, names, model,
                                 RESULTS_DIR / f"03_ensemble_posterior_{model}.png")
        _plot_prior_vs_posterior(pooled, mcmc.samples, names, low, high, model,
                                 RESULTS_DIR / f"03_prior_vs_posterior_{model}.png")
        _plot_post_predictive(pooled, data, model, order,
                              RESULTS_DIR / f"03_post_predictive_npe_{model}.png")
        _plot_ensemble_spread(per_member, mcmc.samples, names, model,
                              RESULTS_DIR / f"03_ensemble_spread_{model}.png")
        _plot_binned_summary(data, mcmc.samples, model, edges, centres,
                             RESULTS_DIR / f"03_binned_summary_{model}.png")

        # NPE vs MCMC posterior means, side by side.
        npe_mean = pooled.numpy().mean(axis=0)
        mcmc_mean = mcmc.samples.mean(axis=0)
        print(f"  {model} posterior means (NPE vs MCMC):")
        for d, nm in enumerate(names):
            print(f"    {nm:<14} NPE={npe_mean[d]:>9.4f}   "
                  f"MCMC={mcmc_mean[d]:>9.4f}   "
                  f"Δ={npe_mean[d] - mcmc_mean[d]:>+9.4f}")
        print()

    print(f"All outputs written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
