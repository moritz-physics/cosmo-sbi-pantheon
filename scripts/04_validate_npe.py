"""04_validate_npe.py — SBC and coverage on simulated test data.

Calibration is checked, not assumed (CLAUDE.md non-negotiable #5).
SBC (Talts et al. 2018) and a coverage test (Hermans et al. 2021) are
run on a single ensemble member per model — per-member diagnostics are
more interpretable than pooled ones.

The script also runs the embedding-network ablation (README finding F7):
for each model it retrains a single flow *without* the embedding network
on the same simulation budget and seed as the saved ensemble, then
re-runs SBC. The paired figures `04_sbc_{model}.png` (with embedding) and
`04_sbc_{model}_no_embedding.png` (without) back F7 directly.

Outputs, per model:
    results/04_sbc_{model}.png
    results/04_sbc_{model}_no_embedding.png
    results/04_coverage_{model}.png
    results/04_calibration_summary_{model}.png
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np

from cosmo_sbi.data import load_pantheon
from cosmo_sbi.inference.diagnostics import run_coverage, run_sbc, sbc_ks
from cosmo_sbi.inference.npe import load_ensemble, train_npe
from cosmo_sbi.priors import (
    PARAM_NAMES_LCDM,
    PARAM_NAMES_WCDM,
    prior_lcdm,
    prior_wcdm,
)
from cosmo_sbi.simulator import make_sbi_simulator
from cosmo_sbi.summaries import make_summary_fn
from cosmo_sbi.utils import RESULTS_DIR, set_seed

SBC_N_SIMS = 500
SBC_N_POST = 1000
COV_N_SIMS = 300
N_BINS = 20
# Training budget / seed for the no-embedding ablation. Kept identical to
# script 03's ensemble member 0 (n_sims=10_000, base_seed=0) so the
# with/without-embedding SBC comparison in F7 is apples-to-apples.
ABLATION_N_SIMS = 10_000
ABLATION_SEED = 0


def _plot_sbc(sbc, names, model, path):
    """Figure 1: SBC rank histograms with the expected uniform band."""
    ranks = sbc.ranks
    n_post = sbc.n_posterior_samples
    n_sims, D = ranks.shape
    table = sbc_ks(ranks, n_post)

    expected = n_sims / N_BINS
    band = 2.0 * np.sqrt(expected)  # ±2σ Poisson

    fig, axes = plt.subplots(1, D, figsize=(5 * D, 4))
    axes = np.atleast_1d(axes)
    for d in range(D):
        ax = axes[d]
        counts, edges, patches = ax.hist(
            ranks[:, d], bins=N_BINS, range=(0, n_post), color="C0",
            edgecolor="white",
        )
        # Red bars outside the ±2σ uniform band.
        for c, patch in zip(counts, patches):
            if c < expected - band or c > expected + band:
                patch.set_facecolor("C3")
        ax.axhline(expected, color="k", ls="--", lw=1.0, label="expected")
        ax.axhspan(expected - band, expected + band, color="grey", alpha=0.25,
                   label="±2σ band")
        ks_stat, ks_p, interp = table[d]
        ax.set_xlabel("SBC rank")
        ax.set_ylabel("count")
        ax.set_title(f"{names[d]}\nKS p={ks_p:.3f} — {interp}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(f"SBC rank histograms — {model}  "
                 f"(flat = calibrated, {n_sims} sims)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_coverage(nominal, empirical, names, model, path):
    """Figure 2: empirical vs nominal coverage, one panel per parameter."""
    D = empirical.shape[0]
    fig, axes = plt.subplots(1, D, figsize=(5 * D, 4))
    axes = np.atleast_1d(axes)
    for d in range(D):
        ax = axes[d]
        emp = empirical[d]
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="perfect")
        ax.plot(nominal, emp, "o-", color="C0", ms=4, label="empirical")
        ax.fill_between(nominal, emp, nominal, where=emp < nominal,
                        color="C3", alpha=0.3, label="overconfident")
        ax.fill_between(nominal, emp, nominal, where=emp >= nominal,
                        color="C0", alpha=0.3, label="underconfident")
        ax.set_xlabel("nominal credible level")
        ax.set_ylabel("empirical coverage")
        ax.set_title(f"Coverage — {model} — {names[d]}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(f"Coverage curves — {model}  (on the diagonal = calibrated)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_calibration_summary(sbc, nominal, empirical, names, model, path):
    """Figure 3: single-glance verdict — KS stats and coverage error."""
    table = sbc_ks(sbc.ranks, sbc.n_posterior_samples)
    ks_stats = np.array([t[0] for t in table])
    ks_ps = np.array([t[1] for t in table])
    cov_err = np.abs(empirical - nominal[None, :]).mean(axis=1)
    colors = ["C2" if p > 0.05 else "C3" for p in ks_ps]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax0.bar(names, ks_stats, color=colors)
    ax0.axhline(0.05, color="k", ls="--", lw=1.0,
                label="≈ KS 0.05 threshold (n=500)")
    ax0.set_ylabel("SBC KS statistic")
    ax0.set_title("SBC uniformity (green = pass, red = fail)")
    ax0.legend(fontsize=8)

    ax1.bar(names, cov_err, color=colors)
    ax1.set_ylabel("mean |empirical − nominal|")
    ax1.set_title("Coverage error (lower = better)")

    fig.suptitle(f"Calibration summary — {model}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _embedding_ablation(model, prior, names, sim, path):
    """Retrain a single flow WITHOUT the embedding net and re-run SBC.

    Backs README finding F7. Trains on the same budget/seed as the saved
    ensemble's member 0 (which uses the embedding), so the only
    difference between `04_sbc_{model}.png` and this figure is the
    embedding network. Returns the per-parameter SBC KS table.
    """
    print(f"Embedding ablation: retraining {model} WITHOUT embedding "
          f"(n_sims={ABLATION_N_SIMS}, seed={ABLATION_SEED}) ...")
    posterior, _ = train_npe(
        sim, prior, n_sims=ABLATION_N_SIMS, flow_kind="maf",
        use_embedding=False, seed=ABLATION_SEED,
    )
    sbc = run_sbc(posterior, prior, sim, n_sims=SBC_N_SIMS,
                  n_posterior_samples=SBC_N_POST, seed=0, param_names=names)
    _plot_sbc(sbc, names, f"{model} (no embedding)", path)
    return sbc_ks(sbc.ranks, sbc.n_posterior_samples)


def main() -> None:
    set_seed(0)
    data = load_pantheon()
    summary_fn = make_summary_fn(data.z, data.mu_err_diag ** 2, data.mu,
                                 n_bins=30)

    configs = {
        "lcdm": (prior_lcdm(), PARAM_NAMES_LCDM),
        "wcdm": (prior_wcdm(), PARAM_NAMES_WCDM),
    }

    for model, (prior, names) in configs.items():
        print(f"\n=== {model.upper()} ===")
        t0 = time.perf_counter()
        ensemble = load_ensemble(RESULTS_DIR / f"03_npe_{model}_ensemble.pkl")
        member = ensemble.posteriors[0]  # SBC on a single member
        sim = make_sbi_simulator(data.z, data.cov_chol, model,
                                 summary_fn=summary_fn)

        print(f"SBC ({SBC_N_SIMS} sims) ...")
        sbc = run_sbc(member, prior, sim, n_sims=SBC_N_SIMS,
                      n_posterior_samples=SBC_N_POST, seed=0,
                      param_names=names)

        print(f"Coverage ({COV_N_SIMS} sims) ...")
        nominal, empirical = run_coverage(member, prior, sim,
                                          n_sims=COV_N_SIMS, seed=0)

        _plot_sbc(sbc, names, model, RESULTS_DIR / f"04_sbc_{model}.png")
        _plot_coverage(nominal, empirical, names, model,
                       RESULTS_DIR / f"04_coverage_{model}.png")
        _plot_calibration_summary(sbc, nominal, empirical, names, model,
                                  RESULTS_DIR / f"04_calibration_summary_{model}.png")

        table = sbc_ks(sbc.ranks, sbc.n_posterior_samples)
        n_pass = sum(1 for _, p, _ in table if p > 0.05)
        verdict = ("CALIBRATED" if n_pass == len(names)
                   else f"{n_pass}/{len(names)} parameters pass SBC")

        # F7: embedding-network ablation — retrain without the embedding.
        ablation_table = _embedding_ablation(
            model, prior, names, sim,
            RESULTS_DIR / f"04_sbc_{model}_no_embedding.png",
        )
        n_pass_noemb = sum(1 for _, p, _ in ablation_table if p > 0.05)

        print(f"  wall-clock: {time.perf_counter() - t0:.1f} s")
        print(f"  VERDICT ({model}): {verdict}")
        print(f"  F7 ablation ({model}): with embedding "
              f"{n_pass}/{len(names)} pass SBC, without embedding "
              f"{n_pass_noemb}/{len(names)} pass SBC")

    print(f"\nAll outputs written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
