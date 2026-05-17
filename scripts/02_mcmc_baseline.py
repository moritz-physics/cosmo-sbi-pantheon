"""02_mcmc_baseline.py — emcee chains for LCDM and wCDM.

Reference posteriors used to validate NPE later. Both runs must
converge (tau well-defined, acceptance ~ 0.2-0.5) before NPE
validation is trustworthy.

For each model, five diagnostic figures plus the saved chain:
    results/02_traces_{model}.png
    results/02_autocorr_{model}.png
    results/02_corner_{model}.png
    results/02_hubble_fit_{model}.png
    results/02_post_predictive_{model}.png
    results/02_mcmc_{model}_chain.npz
    results/02_mcmc_diagnostics.txt   (combined, both models)

Expected wall-clock: LCDM ~1-3 min, wCDM ~2-5 min on CPU.
"""

from __future__ import annotations

import time

import corner
import emcee
import matplotlib.pyplot as plt
import numpy as np
import torch

from cosmo_sbi.cosmology import distance_modulus, luminosity_distance
from cosmo_sbi.data import load_pantheon
from cosmo_sbi.inference.mcmc import run_mcmc, save_mcmc
from cosmo_sbi.priors import PARAM_NAMES_LCDM, PARAM_NAMES_WCDM
from cosmo_sbi.simulator import simulate
from cosmo_sbi.utils import RESULTS_DIR, set_seed

N_STEPS = 20000


def _mu_model(theta: np.ndarray, z_obs: torch.Tensor, model: str) -> np.ndarray:
    """Noise-free model distance moduli for a batch of thetas.

    theta: (n, D) -> returns (n, N).
    """
    theta_t = torch.tensor(np.atleast_2d(theta), dtype=torch.float32)
    Omega_m, Omega_L, H0 = theta_t[:, :3].unbind(-1)
    w0 = theta_t[:, 3] if model == "wcdm" else None
    d_L = luminosity_distance(z_obs, Omega_m, Omega_L, H0, w0)
    return distance_modulus(d_L).numpy()


def _plot_traces(result, names, model, order, path):
    """Figure 1: per-parameter walker traces with the burn-in region."""
    chain = result.chain  # (n_steps, n_walkers, D)
    n_steps, _, D = chain.shape
    fig, axes = plt.subplots(D, 1, figsize=(9, 2.2 * D), sharex=True)
    steps = np.arange(n_steps)
    for d in range(D):
        ax = axes[d]
        ax.plot(steps, chain[:, :, d], color="k", alpha=0.15, lw=0.4)
        ax.axvspan(0, result.burnin, color="red", alpha=0.1)
        ax.axvline(result.burnin, color="red", ls="--", lw=1.2)
        ax.set_ylabel(f"{names[d]}  (τ = {result.tau[d]:.0f})")
    axes[-1].set_xlabel("Step")
    fig.suptitle(f"MCMC traces — {model}")
    fig.savefig(path)
    plt.close(fig)


def _plot_autocorr(result, names, model, path):
    """Figure 2: normalized autocorrelation function per parameter."""
    D = result.samples.shape[1]
    fig, axes = plt.subplots(1, D, figsize=(4 * D, 3.5))
    axes = np.atleast_1d(axes)
    for d in range(D):
        acf = emcee.autocorr.function_1d(result.samples[:, d])
        max_lag = int(min(3 * result.tau[d], len(acf) - 1))
        max_lag = max(max_lag, 1)
        lags = np.arange(max_lag)
        ax = axes[d]
        ax.plot(lags, acf[:max_lag], color="C0")
        ax.axhline(0.0, color="grey", ls="--", lw=1.0)
        ax.axvline(result.tau[d], color="C3", ls="-", lw=1.2,
                   label=f"τ = {result.tau[d]:.0f}")
        ax.set_xlabel("Lag")
        ax.set_ylabel("Autocorrelation")
        ax.set_title(names[d])
        ax.legend(fontsize=8)
    fig.suptitle(f"Autocorrelation — {model}")
    fig.savefig(path)
    plt.close(fig)


def _plot_corner(result, names, model, path):
    """Figure 3: corner plot of the post-burn-in posterior."""
    fig = corner.corner(
        result.samples,
        labels=names,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
    )
    fig.suptitle(f"{model} posterior  (n_eff = {len(result.samples)})", y=1.02)
    fig.savefig(path)
    plt.close(fig)


def _plot_hubble_fit(result, data, model, order, path):
    """Figure 4: Hubble diagram with posterior fit and residuals."""
    z_np = data.z.numpy()
    mu_np = data.mu.numpy()
    err = data.mu_err_diag.numpy()
    zo = z_np[order]

    theta_mean = result.samples.mean(axis=0)
    mu_mean = _mu_model(theta_mean, data.z, model)[0]  # (N,)

    # 68% posterior band from 200 posterior draws.
    rng = np.random.default_rng(0)
    idx = rng.choice(len(result.samples), size=200, replace=False)
    mu_band = _mu_model(result.samples[idx], data.z, model)  # (200, N)
    lo, hi = np.percentile(mu_band, [16, 84], axis=0)

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax0.errorbar(z_np, mu_np, yerr=err, fmt=".", ms=4, alpha=0.5,
                 color="grey", label="Pantheon+ data", zorder=1)
    ax0.fill_between(zo, lo[order], hi[order], color="C0", alpha=0.3,
                     label="68% posterior band", zorder=2)
    ax0.plot(zo, mu_mean[order], color="C1", lw=1.5,
             label="posterior mean fit", zorder=3)
    ax0.set_xscale("log")
    ax0.set_ylabel("Distance modulus μ")
    ax0.set_title(f"Hubble diagram with posterior fit — {model}")
    ax0.legend()

    resid = mu_np - mu_mean
    ax1.errorbar(z_np, resid, yerr=err, fmt=".", ms=4, alpha=0.5, color="grey")
    ax1.axhline(0.0, color="grey", ls="--", lw=1.0)
    ax1.set_xscale("log")
    ax1.set_xlabel("Redshift z")
    ax1.set_ylabel("Residual (mag)")
    fig.savefig(path)
    plt.close(fig)


def _plot_post_predictive(result, data, model, order, path):
    """Figure 5: posterior predictive draws from the generative model."""
    z_np = data.z.numpy()
    mu_np = data.mu.numpy()
    zo = z_np[order]

    rng = np.random.default_rng(0)
    idx = rng.choice(len(result.samples), size=500, replace=False)
    theta = torch.tensor(result.samples[idx], dtype=torch.float32)
    mu_pp = simulate(theta, data.z, data.cov_chol, model, add_noise=True).numpy()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(zo, mu_pp[:, order].T, color="C0", alpha=0.02, lw=0.5)
    ax.scatter(z_np, mu_np, s=4, color="k", alpha=0.5, zorder=3,
               label="Pantheon+ data")
    ax.set_xscale("log")
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("Distance modulus μ")
    ax.set_title(f"Posterior predictive (500 draws, with noise) — {model}")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    set_seed(0)
    data = load_pantheon()
    print(f"Loaded {data.n} Pantheon+ SNe.\n")
    RESULTS_DIR.mkdir(exist_ok=True)
    order = np.argsort(data.z.numpy())

    diag_lines = ["MCMC baseline diagnostics", "=" * 40]
    summary = []

    for model in ("lcdm", "wcdm"):
        names = PARAM_NAMES_LCDM if model == "lcdm" else PARAM_NAMES_WCDM
        print(f"--- Running MCMC: {model} ---")
        t0 = time.perf_counter()
        result = run_mcmc(
            data.z, data.mu, data.cov_chol, model=model,
            n_steps=N_STEPS, seed=0, progress=True,
        )
        wall = time.perf_counter() - t0
        print(f"  wall-clock:         {wall:.1f} s\n")

        save_mcmc(result, RESULTS_DIR / f"02_mcmc_{model}_chain.npz")
        _plot_traces(result, names, model, order,
                     RESULTS_DIR / f"02_traces_{model}.png")
        _plot_autocorr(result, names, model,
                       RESULTS_DIR / f"02_autocorr_{model}.png")
        _plot_corner(result, names, model,
                     RESULTS_DIR / f"02_corner_{model}.png")
        _plot_hubble_fit(result, data, model, order,
                         RESULTS_DIR / f"02_hubble_fit_{model}.png")
        _plot_post_predictive(result, data, model, order,
                              RESULTS_DIR / f"02_post_predictive_{model}.png")

        diag_lines += [
            "",
            f"Model: {model}",
            f"  n_walkers:   {result.n_walkers}",
            f"  n_steps:     {result.n_steps}",
            f"  tau:         {np.array2string(result.tau, precision=2)}",
            f"  burn-in:     {result.burnin}",
            f"  thin:        {result.thin}",
            f"  n_eff:       {len(result.samples)}",
            f"  acceptance:  {result.acceptance_fraction:.3f}",
            f"  wall-clock:  {wall:.1f} s",
        ]
        summary.append((model, result, wall))

    (RESULTS_DIR / "02_mcmc_diagnostics.txt").write_text("\n".join(diag_lines) + "\n")

    print("=== SUMMARY ===")
    for model, result, wall in summary:
        print(f"  {model}:  acceptance={result.acceptance_fraction:.3f}  "
              f"n_eff={len(result.samples)}  wall={wall:.1f}s  "
              f"tau={np.array2string(result.tau, precision=1)}")
    print(f"\nAll outputs written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
