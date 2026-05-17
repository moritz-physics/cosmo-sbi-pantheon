"""05_npe_vs_mcmc.py — overlay NPE and MCMC posteriors on Pantheon+.

The headline figure of the project: the NPE ensemble's posterior
overlaid on the MCMC reference, on the actual Pantheon+ data, for
both LCDM and wCDM.

Outputs:
    results/05_posterior_comparison_lcdm.png
    results/05_posterior_comparison_wcdm.png
    results/05_posterior_summary.csv
        Per-parameter posterior means, std, MCMC means, std, and a
        2-Wasserstein or symmetric-KL distance per marginal.
"""

from __future__ import annotations

from cosmo_sbi.utils import set_seed


def main() -> None:
    set_seed(0)
    # TODO(claude-code):
    #   1. Load Pantheon data.
    #   2. For each model:
    #        Load NPE ensemble; sample posterior at x_obs = data.mu via
    #        sample_ensemble(...). Pool across members.
    #        Load MCMC chain.
    #        Plot overlay via plot_corner_overlay(samples_list=[npe, mcmc],
    #            labels=["NPE", "MCMC"], param_names=...).
    #        Per parameter, compute marginal means / stds for both, and
    #        a discrepancy metric (e.g. |mu_npe - mu_mcmc| / sigma_mcmc).
    #   3. Save the per-parameter summary as CSV.
    pass


if __name__ == "__main__":
    main()
