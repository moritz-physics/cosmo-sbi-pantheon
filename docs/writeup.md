# cosmo-sbi-pantheon: research note

_To be filled in as the project completes. Section headings sketched
below for structure; each section gets ~200–400 words at final
polish._

## Abstract

One paragraph: problem, approach (amortized NPE), result, validation.

## Background and motivation

- The forward problem: cosmological parameters -> distance moduli
  -> Hubble diagram.
- The inverse problem: data -> posterior over parameters. Classical
  approach is MCMC on a tractable Gaussian likelihood.
- Why SBI? Amortization across hypothetical datasets; framework
  generalizes to intractable likelihoods (CMB foregrounds, galaxy
  surveys, ...).
- The emulator-vs-NPE distinction. Prior work (2 years ago, separate
  repo) trained an MLP as a forward-model emulator and ran MCMC on
  the emulated likelihood. This work estimates the posterior
  directly. Same data, different NN role.

## Methods

### Data and likelihood

- Pantheon+ catalog (1701 SNe Ia, Brout 2022).
- Full stat+sys covariance matrix (not diagonal).
- Gaussian likelihood: log L = -0.5 * r.T @ C_inv @ r + const.

### Forward model

- Vectorized d_L(z) for LCDM (3 params) and wCDM (4 params).
- Curvature free; flat/open/closed branches handled analytically.
- Cumulative-trapezoid integration on a fixed z-grid (1024 points),
  interpolated to Pantheon redshifts. Replaces the scipy.quad
  bottleneck in prior work.

### MCMC reference (emcee)

- Multi-chain ensemble sampler.
- Convergence: integrated autocorrelation time, R-hat, burn-in
  discard.
- Priors: see CLAUDE.md.

### Neural posterior estimation

- Conditional masked autoregressive flow (MAF) via sbi.
- Single-round amortized NPE (not sequential).
- 10k–100k simulations per training round (sweep).
- Deep ensemble: K=5 flows with different seeds. Spread between
  members is the flow's epistemic uncertainty.

### Validation

- SBC ranks (Talts et al. 2018).
- Coverage tests (Hermans et al. 2021).
- Posterior recovery vs MCMC on the actual Pantheon+ observation.
- Posterior predictive checks: simulate from posterior, compare
  residuals to data.

### Model comparison

- Log-evidence via dynesty nested sampling on the analytic
  likelihood, for both LCDM and wCDM.
- Bayes factor: ln(Z_wCDM / Z_LCDM).
- Discussion of how this could be done within SBI via NRE.

## Findings

Numbered F1, F2, ... as in sibling projects.

## Limitations and honest caveats

- Single dataset; conclusions are about this snapshot of cosmology.
- Gaussian likelihood assumption; outliers or non-Gaussian residuals
  not modeled.
- NPE-vs-MCMC comparison validates NPE on a problem where MCMC is
  fast and correct. The amortization argument matters more when
  MCMC is slow or impossible — flag this honestly.
- Prior dependence; mention any sensitivity tests.

## What I learned

Numbered or thematic, in the same style as sibling project writeups.

## References

Inherited from CLAUDE.md.
