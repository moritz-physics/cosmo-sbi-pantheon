"""02_mcmc_baseline.py — emcee chains for LCDM and wCDM.

Reference posteriors used to validate NPE later. Both runs must
converge (tau well-defined, R-hat ~ 1, acceptance ~ 0.2-0.5) before
NPE validation is trustworthy.

Outputs:
    results/02_mcmc_lcdm_chain.npz
    results/02_mcmc_wcdm_chain.npz
    results/02_mcmc_lcdm_corner.png
    results/02_mcmc_wcdm_corner.png
    results/02_mcmc_diagnostics.txt
"""

from __future__ import annotations

from cosmo_sbi.utils import RESULTS_DIR, set_seed


def main() -> None:
    set_seed(0)
    # TODO(claude-code):
    #   1. data = load_pantheon().
    #   2. For each model in ("lcdm", "wcdm"):
    #        result = run_mcmc(data.z, data.mu, data.cov_chol, model=model, ...)
    #        save_mcmc(result, results / f"02_mcmc_{model}_chain.npz")
    #        Make a corner plot from result.samples.
    #        Append (model, tau, acceptance, n_walkers, burnin, thin) to a
    #        diagnostics text file.
    #   3. Print a summary table at the end.
    pass


if __name__ == "__main__":
    main()
