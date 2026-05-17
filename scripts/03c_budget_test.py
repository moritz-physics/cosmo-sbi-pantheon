"""03c_budget_test.py — Phase 3 Branch B: does more simulation budget fix
the NPE bias?

The oracle test (03b) returned VERDICT: biased on simulated data — the
NPE recovers H0 (slope ~1.0) but collapses Omega_m / Omega_Lambda
toward the prior mean (slope ~0.4). That is a training-failure
signature, not a degeneracy-ridge artefact.

This script retrains the LCDM ensemble with n_sims=50_000 (k=3) and
re-runs the oracle recovery test, side by side with the 10k ensemble,
on an identical set of simulated observations.

Outputs:
    results/03_npe_lcdm_ensemble_50k.pkl
    results/03b_comparison_lcdm.png
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from cosmo_sbi.data import load_pantheon
from cosmo_sbi.inference.mcmc import load_mcmc
from cosmo_sbi.inference.npe import (
    load_ensemble,
    sample_ensemble,
    save_ensemble,
    train_npe_ensemble,
)
from cosmo_sbi.priors import PARAM_NAMES_LCDM, prior_lcdm
from cosmo_sbi.simulator import make_sbi_simulator, simulate
from cosmo_sbi.summaries import make_summary_fn
from cosmo_sbi.utils import RESULTS_DIR, set_seed

N_TEST = 100
N_PER_MEMBER = 500
MODEL = "lcdm"


def simulate_test_obs(data, summary_fn, theta_true_all):
    """Simulate one observation summary per truth (shared across ensembles)."""
    set_seed(0)  # fix the noise draw so 10k and 50k see identical data
    x_sums = []
    for theta_true in theta_true_all:
        theta_t = torch.tensor(theta_true, dtype=torch.float32)
        x_raw = simulate(theta_t.unsqueeze(0), z_obs=data.z,
                         cov_chol=data.cov_chol, model=MODEL,
                         add_noise=True)[0]
        x_sums.append(summary_fn(x_raw.unsqueeze(0))[0])
    return x_sums


def recover(ensemble, x_sums, theta_true_all):
    """NPE posterior mean per test case. Returns means, in68 — (N_TEST, D)."""
    means, in68 = [], []
    for x_sum, theta_true in zip(x_sums, theta_true_all):
        _, pooled = sample_ensemble(ensemble, x_sum, n_per_member=N_PER_MEMBER)
        mean = pooled.mean(0).numpy()
        std = pooled.std(0).numpy()
        means.append(mean)
        in68.append(np.abs(mean - theta_true) < std)
    return np.array(means), np.array(in68)


def aggregate(npe_means, theta_true_all, in68):
    D = npe_means.shape[1]
    mean_bias = (npe_means - theta_true_all).mean(axis=0)
    std_bias = (npe_means - theta_true_all).std(axis=0)
    slopes = np.array([
        np.polyfit(theta_true_all[:, d], npe_means[:, d], 1)[0]
        for d in range(D)
    ])
    coverage68 = in68.mean(axis=0)
    return mean_bias, std_bias, slopes, coverage68


def print_table(label, names, mean_bias, std_bias, slopes, coverage68):
    print(f"\n{label}")
    print("┌──────────────┬──────────┬──────────┬──────────┬────────────┐")
    print("│ Parameter    │ mean_bias│ std_bias │ slope    │ coverage68 │")
    print("├──────────────┼──────────┼──────────┼──────────┼────────────┤")
    for d in range(len(names)):
        print(f"│ {names[d]:<12} │ {mean_bias[d]:>+8.4f} │ "
              f"{std_bias[d]:>8.4f} │ {slopes[d]:>8.4f} │ "
              f"{coverage68[d]:>10.3f} │")
    print("└──────────────┴──────────┴──────────┴──────────┴────────────┘")


def main() -> None:
    set_seed(0)
    data = load_pantheon()
    mcmc = load_mcmc(RESULTS_DIR / f"02_mcmc_{MODEL}_chain.npz")
    summary_fn = make_summary_fn(data.z, data.mu_err_diag ** 2, data.mu,
                                 n_bins=30)
    names = PARAM_NAMES_LCDM

    # Retrain LCDM with a 5x larger simulation budget.
    print("Training LCDM ensemble with n_sims=50_000, k=3 ...")
    sim = make_sbi_simulator(data.z, data.cov_chol, MODEL, summary_fn=summary_fn)
    t0 = time.perf_counter()
    ensemble_50k = train_npe_ensemble(
        sim, prior_lcdm(), MODEL, n_sims=50_000, k=3, flow_kind="maf",
        base_seed=0,
    )
    print(f"  50k training wall-clock: {time.perf_counter() - t0:.1f} s")
    save_ensemble(ensemble_50k, RESULTS_DIR / "03_npe_lcdm_ensemble_50k.pkl")

    ensemble_10k = load_ensemble(RESULTS_DIR / f"03_npe_{MODEL}_ensemble.pkl")

    # Identical simulated observations for both ensembles.
    samples = mcmc.samples
    stride = max(1, len(samples) // N_TEST)
    theta_true_all = samples[::stride][:N_TEST]
    x_sums = simulate_test_obs(data, summary_fn, theta_true_all)
    print(f"\nOracle test: {len(theta_true_all)} shared simulated observations.")

    means_10k, in68_10k = recover(ensemble_10k, x_sums, theta_true_all)
    means_50k, in68_50k = recover(ensemble_50k, x_sums, theta_true_all)

    agg_10k = aggregate(means_10k, theta_true_all, in68_10k)
    agg_50k = aggregate(means_50k, theta_true_all, in68_50k)
    print_table("=== 10k ensemble ===", names, *agg_10k)
    print_table("=== 50k ensemble ===", names, *agg_50k)

    # Comparison figure: Omega_m recovery, 10k vs 50k.
    i_om = 0
    tt = theta_true_all[:, i_om]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    for ax, means, n in (
        (axes[0], means_10k, 10_000),
        (axes[1], means_50k, 50_000),
    ):
        nm = means[:, i_om]
        ax.scatter(tt, nm, s=20, alpha=0.6, color="C0")
        lo = min(tt.min(), nm.min())
        hi = max(tt.max(), nm.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, label="y = x")
        slope, intercept = np.polyfit(tt, nm, 1)
        xg = np.linspace(tt.min(), tt.max(), 50)
        ax.plot(xg, slope * xg + intercept, color="C3", lw=1.5, label="fit")
        ax.set_xlabel("Omega_m true")
        ax.set_ylabel("Omega_m NPE mean")
        ax.set_title(f"n_sims = {n:,}   (slope = {slope:.3f})")
        ax.legend(fontsize=9)
    fig.suptitle("Omega_m recovery: 10k vs 50k simulation budget — lcdm")
    fig.tight_layout()
    out = RESULTS_DIR / "03b_comparison_lcdm.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"\nSaved {out}")

    # Recommendation.
    slope_om_50k = agg_50k[2][i_om]
    print()
    if slope_om_50k > 0.8:
        print(f"RECOMMENDATION: 50k Omega_m slope = {slope_om_50k:.3f} > 0.8. "
              "Simulation budget is the fix; use 100k for the final run.")
    elif slope_om_50k < 0.7:
        print(f"RECOMMENDATION: 50k Omega_m slope = {slope_om_50k:.3f} < 0.7. "
              "Budget is not the problem — something architectural is wrong. "
              "Report back.")
    else:
        print(f"RECOMMENDATION: 50k Omega_m slope = {slope_om_50k:.3f} "
              "(0.7-0.8). Budget helps but is not sufficient alone; "
              "a larger run plus an architecture review is warranted.")


if __name__ == "__main__":
    main()
