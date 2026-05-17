# Results

Regenerable artefacts (PNGs, CSVs, NPYs, pickles) produced by the
scripts. Everything in this directory is `.gitignored` except this
README — running the scripts will repopulate it.

## Expected outputs

- `00_hubble_diagram.png` — sanity-check Hubble diagram with error bars
- `01_forward_model_validation.png` — vectorized d_L vs scipy.quad
- `02_mcmc_lcdm_corner.png`, `02_mcmc_wcdm_corner.png` — emcee corners
- `02_mcmc_*_chain.npy` — saved chains, post-burn-in, thinned
- `02_mcmc_diagnostics.txt` — R-hat, tau, acceptance rates
- `03_npe_lcdm_ensemble.pkl`, `03_npe_wcdm_ensemble.pkl` — K trained
  posteriors per model
- `04_sbc_*.png`, `04_coverage_*.png` — calibration diagnostics
- `05_posterior_comparison_*.png` — NPE vs MCMC overlay corner plots
- `06_evidence_summary.txt` — log Z for both models, log BF
- `06_posterior_predictive_*.png` — posterior predictive checks
