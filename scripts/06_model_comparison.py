"""06_model_comparison.py — log Z for LCDM and wCDM, posterior predictive.

Two pieces:

1. **Log evidence via dynesty** for both models on the actual Pantheon+
   data, using the analytic Gaussian likelihood (NOT the NPE flow).
   Reports log Z, its dynesty error estimate, and the log Bayes factor
   ln(Z_wCDM / Z_LCDM), interpreted per Kass & Raftery (1995).

2. **Posterior predictive check** on the preferred model: the dynesty
   posterior is resampled to equal weight by its importance weights,
   noise-free model curves are simulated, and 68/95% bands are drawn
   against the Hubble diagram.

Outputs:
    results/06_evidence_summary.txt
    results/06_posterior_predictive_{model}.png
"""

from __future__ import annotations

import time

import dynesty
import matplotlib.pyplot as plt
import numpy as np
import torch

from cosmo_sbi.data import load_pantheon
from cosmo_sbi.inference.model_comparison import compute_evidence, log_bayes_factor
from cosmo_sbi.simulator import simulate
from cosmo_sbi.utils import RESULTS_DIR, set_seed

N_LIVE = 500
N_PREDICTIVE = 500


def kass_raftery(abs_log_bf: float) -> str:
    """Evidence strength for |log BF| on the natural-log scale."""
    if abs_log_bf < 1.0:
        return "not worth more than a bare mention"
    if abs_log_bf < 3.0:
        return "positive"
    if abs_log_bf < 5.0:
        return "strong"
    return "very strong"


def _plot_posterior_predictive(theta, data, model, path):
    """Noise-free posterior predictive bands against the Hubble diagram."""
    curves = simulate(theta, z_obs=data.z, cov_chol=data.cov_chol,
                      model=model, add_noise=False).numpy()  # (n, N)
    z = data.z.numpy()
    mu = data.mu.numpy()
    err = data.mu_err_diag.numpy()
    order = np.argsort(z)
    zo = z[order]

    lo95, lo68, med, hi68, hi95 = np.percentile(
        curves, [2.5, 16, 50, 84, 97.5], axis=0
    )

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax0.errorbar(z, mu, yerr=err, fmt=".", ms=4, alpha=0.5, color="grey",
                 label="Pantheon+ data", zorder=1)
    ax0.fill_between(zo, lo95[order], hi95[order], color="C0", alpha=0.2,
                     label="95% predictive", zorder=2)
    ax0.fill_between(zo, lo68[order], hi68[order], color="C0", alpha=0.4,
                     label="68% predictive", zorder=3)
    ax0.plot(zo, med[order], color="C1", lw=1.5, label="median", zorder=4)
    ax0.set_xscale("log")
    ax0.set_ylabel("Distance modulus μ")
    ax0.set_title(f"Posterior predictive (dynesty, {model.upper()}) — Pantheon+")
    ax0.legend()

    resid = mu - med
    ax1.errorbar(z, resid, yerr=err, fmt=".", ms=4, alpha=0.5, color="grey")
    ax1.axhline(0.0, color="grey", ls="--", lw=1.0)
    ax1.set_xscale("log")
    ax1.set_xlabel("Redshift z")
    ax1.set_ylabel("Residual (mag)")
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    set_seed(0)
    data = load_pantheon()
    RESULTS_DIR.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    print("Running nested sampling for LCDM ...")
    ev_lcdm = compute_evidence(data.z, data.mu, data.cov_chol, "lcdm",
                               n_live=N_LIVE, seed=0)
    print(f"  log Z (LCDM) = {ev_lcdm.log_z:.3f} ± {ev_lcdm.log_z_err:.3f}")
    print("Running nested sampling for wCDM ...")
    ev_wcdm = compute_evidence(data.z, data.mu, data.cov_chol, "wcdm",
                               n_live=N_LIVE, seed=0)
    print(f"  log Z (wCDM) = {ev_wcdm.log_z:.3f} ± {ev_wcdm.log_z_err:.3f}")

    log_bf, log_bf_err = log_bayes_factor(ev_wcdm, ev_lcdm)
    favored = "wCDM" if log_bf > 0 else "LCDM"
    strength = kass_raftery(abs(log_bf))
    wall = time.perf_counter() - t0

    interpretation = (
        f"log BF = ln(Z_wCDM / Z_LCDM) = {log_bf:+.3f} ± {log_bf_err:.3f}.\n"
        f"The Bayes factor favors {favored}; on the Kass & Raftery (1995) "
        f"scale this is '{strength}' evidence (|log BF| = {abs(log_bf):.3f}).\n"
        f"wCDM adds one parameter (w0). With w0 poorly constrained by SNe "
        f"alone, the marginal likelihood charges wCDM an Occam penalty for "
        f"prior volume the data does not use, so LCDM is expected to win "
        f"unless the data demands w0 != -1."
    )

    summary = (
        "Bayesian model comparison — Pantheon+ (analytic Gaussian likelihood)\n"
        + "=" * 68 + "\n"
        + f"Nested sampling: dynesty, {N_LIVE} live points, seed 0.\n\n"
        f"log Z (LCDM) = {ev_lcdm.log_z:10.3f} ± {ev_lcdm.log_z_err:.3f}\n"
        f"log Z (wCDM) = {ev_wcdm.log_z:10.3f} ± {ev_wcdm.log_z_err:.3f}\n\n"
        f"{interpretation}\n\n"
        f"Preferred model: {favored}\n"
        f"Nested-sampling wall-clock: {wall:.1f} s\n"
    )
    (RESULTS_DIR / "06_evidence_summary.txt").write_text(summary)
    print("\n" + summary)

    # Posterior predictive on the preferred model — dynesty posterior
    # resampled to equal weight by its importance weights.
    ev_pref = ev_wcdm if favored == "wCDM" else ev_lcdm
    model_key = ev_pref.model
    equal = dynesty.utils.resample_equal(ev_pref.samples, ev_pref.weights)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(equal), size=min(N_PREDICTIVE, len(equal)),
                      replace=False)
    theta = torch.tensor(equal[pick], dtype=torch.float32)
    out = RESULTS_DIR / f"06_posterior_predictive_{model_key}.png"
    _plot_posterior_predictive(theta, data, model_key, out)
    print(f"Saved posterior predictive to {out}")


if __name__ == "__main__":
    main()
