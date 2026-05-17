# CLAUDE.md — cosmo-sbi-pantheon

## Project

Research project applying Simulation-Based Inference (SBI), specifically
Neural Posterior Estimation (NPE), to estimate cosmological parameters
from the Pantheon+ Type Ia supernova compilation. A conditional
normalizing flow learns the amortized posterior p(theta | x) for both
LCDM (3 parameters) and wCDM (4 parameters; w0 free) models, validated
against an emcee-based MCMC reference posterior on the analytic
Gaussian likelihood. A Bayes-factor model comparison via nested
sampling caps the work off.

Owner: physics/AI master's student at LMU Munich, exchange at
University of Melbourne. The project demonstrates research-grade ML
applied to a real physics dataset and serves the MCML PhD trajectory.
Prioritize correctness, clarity, and pedagogical value over raw speed.

## Background context (from prior work, two years old)

The owner previously trained a TF/Keras MLP as an *emulator* for the
forward map d_L(theta, z), then ran hand-rolled Metropolis-Hastings on
the emulated likelihood. That code lives elsewhere and is not part of
this project. It is referenced in docs/writeup.md as the contrast point
against which NPE is positioned: the prior approach *emulates the
forward model*; this project *estimates the posterior directly*. The
distinction matters and is the spine of the writeup.

## Non-Negotiables

1. **Full covariance.** The Pantheon+ Gaussian likelihood uses the full
   stat+sys covariance matrix C, not just diagonal errors:
       log L = -0.5 * r.T @ C_inv @ r + const
   where r is the (mu_obs - mu_model) residual vector. Using only the
   diagonal silently underestimates parameter uncertainties and is the
   most common methodological error in beginner cosmology fits.

2. **MCMC must be trustworthy.** The MCMC reference posterior is the
   ground truth against which NPE is validated. Use emcee, not
   hand-rolled M-H. Run multiple chains (default 4 walkers per dim or
   more), report integrated autocorrelation time, discard burn-in based
   on tau, thin appropriately. If NPE is validated against a
   non-converged MCMC, the validation means nothing.

3. **No look-into-data.** Priors are set before looking at Pantheon+
   summary statistics. Don't tune priors to the observed posterior.
   Document the priors and their justifications.

4. **Reproducibility.** Every script seeds numpy, torch, and any random
   sampler. emcee state initialised from the seed. Document expected
   wall-clock per script. Identical seeds must produce identical
   outputs.

5. **NPE calibration is checked, not assumed.** Every trained NPE
   produces an SBC plot (Talts et al. 2018) and a coverage plot
   (Hermans et al. 2021) before its posterior is taken seriously. An
   uncalibrated posterior is worse than no posterior — it gives
   confidently wrong answers.

6. **Deep ensemble for flow epistemic uncertainty.** NPE is trained K
   times (default K=5) with different seeds. The spread between
   ensemble members is the flow's own uncertainty about the posterior,
   distinct from and reported alongside the posterior's parametric
   width.

7. **No silent NaN handling.** Explicit drop, fill with documented
   rule, or raise. NaNs in likelihoods or distance moduli raise loudly.

## Domain Conventions

- Hubble constant H0 in km/s/Mpc.
- Speed of light c = 299792.458 km/s (defined exact).
- Luminosity distance d_L computed in Gpc inside the package;
  converted to Mpc only at the distance-modulus boundary where the
  formula mu = 5*log10(d_L[Mpc]) + 25 needs Mpc.
- Parameter ordering, fixed throughout:
    LCDM:  [Omega_m, Omega_Lambda, H0]
    wCDM:  [Omega_m, Omega_Lambda, H0, w0]
- Curvature **free**, not flat. Omega_k = 1 - Omega_m - Omega_Lambda
  follows from the other two and can be positive (open), negative
  (closed), or zero (flat). The d_L formula handles all three cases
  analytically (sinh / sin / identity branches).
- Prior ranges (justified in docs/writeup.md):
    Omega_m       in [0.15, 0.5]
    Omega_Lambda  in [0.45, 0.8]
    H0            in [60, 80]
    w0            in [-1.5, -0.5]    (wCDM only)

## Stack

- Python 3.12+
- Package management: **uv** (uv add, uv sync, uv run, uv lock)
- Core numeric: numpy, scipy, pandas
- ML: torch, sbi
- MCMC: emcee
- Nested sampling: dynesty (model comparison only)
- Plotting: matplotlib, corner
- Testing: pytest
- Linting: ruff

Avoid: tensorflow (this is a torch project), heavy probabilistic
programming frameworks (pyro, numpyro) unless a measurement justifies
them, and any library that hides the likelihood.

## Repo Layout

```
src/cosmo_sbi/        importable package
  cosmology.py        vectorized d_L(z) for LCDM and wCDM
  data.py             Pantheon+ catalog + full covariance loader
  simulator.py        forward simulator: theta -> mu_obs + noise from C
  priors.py           torch Distribution priors for both models
  plotting.py         consistent plot style (corner, residuals, SBC)
  utils.py            set_seed, get_device, repo paths
  inference/
    mcmc.py           emcee-based reference MCMC
    npe.py            NPE training (single flow + deep ensemble)
    diagnostics.py    SBC, coverage, posterior predictive checks
    model_comparison.py  Bayes factor via dynesty nested sampling

scripts/              numbered runnable entry points
  00_data_check.py            sanity-check Pantheon+ load and Hubble diagram
  01_forward_model.py         validate vectorized d_L vs scipy.quad
  02_mcmc_baseline.py         emcee chains for LCDM and wCDM
  03_train_npe.py             train NPE ensemble for both models
  04_validate_npe.py          SBC + coverage on simulated test set
  05_npe_vs_mcmc.py           overlay NPE and MCMC on Pantheon+ obs
  06_model_comparison.py      log-evidence for LCDM and wCDM, log BF

tests/                pytest; mirrors src/ structure
notebooks/            walkthrough.ipynb — end-to-end story
results/              regenerable PNGs/CSVs/NPYs; gitignored except README
data/                 gitignored except README with download instructions
docs/                 writeup.md
```

## Code Style

- Vectorized numpy/torch first. Loops only when sequential dependency is
  intrinsic (MCMC iteration, nested-sampling live-point updates) and
  documented in a comment.
- Type hints on all public functions. NumPy-style docstrings.
- Pure functions over stateful objects where possible.
- Tensors live on a chosen device; CPU is default; MPS if available
  and a measurement supports it. Convert to numpy only at plotting and
  reporting boundaries.
- No silent NaN handling.
- Public API exposed via package __init__ files explicitly. Don't
  rely on submodule auto-import.

## Performance Notes

- The vectorized d_L computation uses cumulative-trapezoid integration
  on a fixed z-grid (default 1024 points from 0 to z_max), interpolated
  to Pantheon redshifts. Replaces scipy.quad + np.vectorize from the
  prior work, which was the bottleneck.
- Target: 1000 parameter vectors x 1701 redshifts in ~50 ms on CPU.
- NPE training on 10k–100k simulations: minutes on CPU/MPS for the
  small flows used here (~3–5 transforms, ~50 hidden units per
  transform). MPS rarely helps at this scale — measure before trusting.
- emcee with full covariance: pre-compute and cache cholesky(C) once;
  each likelihood evaluation is then a single triangular solve.
- Nested sampling for evidence: default ~500 live points, expect minutes.

## Methodology Lessons (carry forward from sibling projects)

These are conventions accumulated across Backtest-Engine,
pairs-trading-research, and deep-hedging-research that apply here too:

- "Plans first, code second." Non-trivial code is reviewed in plan
  form before implementation. Catches design errors cheaply.
- "Vectorization is the silent default." Loops over data are the wrong
  level of abstraction unless there's a sequential dependency.
- "Measure before optimizing." Apply speed/optimization concepts only
  when something measurably needs them.
- "Three-way data split for selection-vs-evaluation problems." Here
  the analog is: simulated test set for NPE validation, real Pantheon+
  for the headline result. Don't tune NPE on Pantheon+.
- "Diagnostic plots are research findings." SBC, coverage, posterior
  predictive — these aren't sanity checks, they're outputs.
- "Plot the difference, not the raw quantity." When comparing NPE and
  MCMC posteriors, overlay AND plot the difference (e.g. KL divergence
  per parameter, marginal residual).

## References

- Cranmer, Brehmer, Louppe (2020), "The frontier of simulation-based
  inference," PNAS.
- Papamakarios et al. (2021), "Normalizing flows for probabilistic
  modeling and inference," JMLR.
- Tejero-Cantero et al. (2020), "sbi: a toolkit for simulation-based
  inference," JOSS.
- Talts, Betancourt, Simpson, Vehtari, Gelman (2018), "Validating
  Bayesian inference algorithms with simulation-based calibration."
- Hermans et al. (2021), "A trust crisis in simulation-based
  inference? Your posterior approximations can be unfaithful."
- Scolnic et al. (2022), "The Pantheon+ analysis: the full data set
  and light-curve release," ApJ 938, 113.
- Brout et al. (2022), "The Pantheon+ analysis: cosmological
  constraints," ApJ 938, 110.
- Foreman-Mackey et al. (2013), "emcee: the MCMC hammer," PASP.
- Speagle (2020), "dynesty: a dynamic nested sampling package," MNRAS.
- Lakshminarayanan, Pritzel, Blundell (2017), "Simple and scalable
  predictive uncertainty estimation using deep ensembles," NeurIPS.
