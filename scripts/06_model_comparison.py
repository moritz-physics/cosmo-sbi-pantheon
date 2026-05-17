"""06_model_comparison.py — log Z for LCDM and wCDM, posterior predictive.

Two pieces:

1. **Log evidence via dynesty** for both models on the actual Pantheon+
   data, using the analytic Gaussian likelihood (NOT the NPE flow).
   Report log Z, its dynesty error estimate, and the log Bayes factor
   ln(Z_wCDM / Z_LCDM).

2. **Posterior predictive check** for the preferred model: draw theta
   from the NPE ensemble posterior, simulate observations, plot the
   posterior predictive band against the data on the Hubble diagram.

Outputs:
    results/06_evidence_summary.txt
    results/06_posterior_predictive_<model>.png
"""

from __future__ import annotations

from cosmo_sbi.utils import RESULTS_DIR, set_seed


def main() -> None:
    set_seed(0)
    # TODO(claude-code):
    #   1. data = load_pantheon().
    #   2. ev_lcdm = compute_evidence(data.z, data.mu, data.cov_chol, "lcdm")
    #      ev_wcdm = compute_evidence(data.z, data.mu, data.cov_chol, "wcdm")
    #   3. log_bf, log_bf_err = log_bayes_factor(ev_wcdm, ev_lcdm).
    #   4. Write evidence_summary.txt:
    #        log Z (LCDM) = ... +/- ...
    #        log Z (wCDM) = ... +/- ...
    #        log BF (wCDM / LCDM) = ... +/- ...
    #        Interpretation per Kass-Raftery.
    #   5. Posterior predictive: pick the preferred model (higher log Z),
    #      sample its NPE ensemble at x_obs, simulate noise-free model
    #      curves, plot 68/95% bands via plot_posterior_predictive.
    pass


if __name__ == "__main__":
    main()
