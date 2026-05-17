"""03b_oracle_test.py — does the NPE recover known truths?

Earlier versions of this oracle drew theta_true from the MCMC chain.
That was a confound: the MCMC chain is narrow and offset from the
prior, so a *correct* posterior mean — a shrinkage estimator — regresses
toward the prior and produces slope < 1 by construction. The oracle was
measuring shrinkage, not bias.

This version draws theta_true from the prior. For a well-trained
amortized posterior the recovery slope should now be close to 1.0,
because the truths are prior-distributed and there is no shrinkage
artefact left to mistake for bias.

The NPE ensemble is loaded from disk (no retraining).

Outputs:
    results/03b_oracle_recovery_lcdm.png
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch

from cosmo_sbi.data import load_pantheon
from cosmo_sbi.inference.npe import load_ensemble, sample_ensemble
from cosmo_sbi.priors import PARAM_NAMES_LCDM, prior_lcdm
from cosmo_sbi.simulator import simulate
from cosmo_sbi.summaries import make_summary_fn
from cosmo_sbi.utils import RESULTS_DIR, set_seed

N_TEST = 100
N_PER_MEMBER = 500
MODEL = "lcdm"


def run_oracle(ensemble, data, summary_fn, theta_true_all):
    """Recover each theta_true from a simulated observation.

    Returns npe_means, npe_stds, in68 — each (N_TEST, D).
    """
    npe_means, npe_stds, in68 = [], [], []
    for i, theta_true in enumerate(theta_true_all):
        theta_t = torch.tensor(theta_true, dtype=torch.float32)
        x_raw = simulate(theta_t.unsqueeze(0), z_obs=data.z,
                         cov_chol=data.cov_chol, model=MODEL,
                         add_noise=True)[0]
        x_sum = summary_fn(x_raw.unsqueeze(0))[0]
        _, pooled = sample_ensemble(ensemble, x_sum, n_per_member=N_PER_MEMBER)
        mean = pooled.mean(0).numpy()
        std = pooled.std(0).numpy()
        npe_means.append(mean)
        npe_stds.append(std)
        in68.append(np.abs(mean - theta_true) < std)
        if (i + 1) % 25 == 0:
            print(f"  oracle test case {i + 1}/{len(theta_true_all)}")
    return (np.array(npe_means), np.array(npe_stds), np.array(in68))


def main() -> None:
    set_seed(0)
    data = load_pantheon()
    summary_fn = make_summary_fn(data.z, data.mu_err_diag ** 2, data.mu,
                                 n_bins=30)
    ensemble = load_ensemble(RESULTS_DIR / f"03_npe_{MODEL}_ensemble.pkl")

    # Truths drawn from the prior — removes the shrinkage confound.
    theta_true_all = prior_lcdm().sample((N_TEST,)).numpy()
    print(f"Oracle test: {N_TEST} truths drawn from the LCDM prior.\n")

    npe_means, npe_stds, in68 = run_oracle(
        ensemble, data, summary_fn, theta_true_all
    )

    names = PARAM_NAMES_LCDM
    D = len(names)

    mean_bias = (npe_means - theta_true_all).mean(axis=0)
    std_bias = (npe_means - theta_true_all).std(axis=0)
    slopes = np.array([
        np.polyfit(theta_true_all[:, d], npe_means[:, d], 1)[0]
        for d in range(D)
    ])
    coverage68 = in68.mean(axis=0)

    # ----- figure: recovery scatter (row 1) + bias (row 2) -----
    fig, axes = plt.subplots(2, D, figsize=(5 * D, 9))
    for d in range(D):
        tt = theta_true_all[:, d]
        nm = npe_means[:, d]

        ax = axes[0, d]
        ax.scatter(tt, nm, s=18, alpha=0.6, color="C0")
        lo = min(tt.min(), nm.min())
        hi = max(tt.max(), nm.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, label="y = x")
        slope, intercept = np.polyfit(tt, nm, 1)
        xg = np.linspace(tt.min(), tt.max(), 50)
        ax.plot(xg, slope * xg + intercept, color="C3", lw=1.5,
                label=f"fit (slope={slope:.2f})")
        ax.set_xlabel(f"{names[d]} true")
        ax.set_ylabel(f"{names[d]} NPE mean")
        ax.set_title(f"Recovery — {names[d]}")
        ax.legend(fontsize=8)

        ax = axes[1, d]
        ax.scatter(tt, nm - tt, s=18, alpha=0.6, color="C0")
        ax.axhline(0.0, color="k", ls="--", lw=1.0)
        ax.set_xlabel(f"{names[d]} true")
        ax.set_ylabel("NPE mean − true")
        ax.set_title(f"Bias — {names[d]}  (mean={mean_bias[d]:+.4f})")
    fig.suptitle(f"NPE oracle recovery test (prior-drawn truths) — {MODEL}")
    fig.tight_layout()
    out = RESULTS_DIR / f"03b_oracle_recovery_{MODEL}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"\nSaved {out}\n")

    # ----- summary table -----
    print("┌──────────────┬──────────┬──────────┬──────────┬────────────┐")
    print("│ Parameter    │ mean_bias│ std_bias │ slope    │ coverage68 │")
    print("├──────────────┼──────────┼──────────┼──────────┼────────────┤")
    for d in range(D):
        print(f"│ {names[d]:<12} │ {mean_bias[d]:>+8.4f} │ "
              f"{std_bias[d]:>8.4f} │ {slopes[d]:>8.4f} │ "
              f"{coverage68[d]:>10.3f} │")
    print("└──────────────┴──────────┴──────────┴──────────┴────────────┘\n")

    # ----- verdict -----
    if np.all(slopes > 0.6):
        print(f"ORACLE CONFIRMED: all recovery slopes > 0.6 "
              f"(min {slopes.min():.3f}). The prior-drawn oracle no longer "
              "shows a spurious prior-collapse — proceed to SBC.")
    else:
        worst = int(np.argmin(slopes))
        print(f"ORACLE NOT CONFIRMED: {names[worst]} slope = "
              f"{slopes[worst]:.3f} < 0.6. Stop and report back.")


if __name__ == "__main__":
    main()
