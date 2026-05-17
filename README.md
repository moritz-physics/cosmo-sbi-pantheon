# cosmo-sbi-pantheon

Simulation-based inference for cosmological parameters from the Pantheon+
Type Ia supernova compilation. A conditional normalizing flow learns the
amortized posterior `p(θ | x)` for the LCDM (3-parameter) and wCDM
(4-parameter) models. Every flow is validated against an emcee MCMC
reference and checked for calibration with SBC and coverage tests; a
Bayes-factor model comparison via nested sampling caps the work off.

The point of the project is not "NPE recovers the cosmology" — MCMC already
does that, fast. The point is **the calibration check**: in SBI a flow that
looks plausible can be confidently wrong, and only SBC / coverage tell you
which. One of the two models here passes; one fails; the project is honest
about both.

## Quick start

```sh
git clone <repo-url> cosmo-sbi-pantheon
cd cosmo-sbi-pantheon
uv sync
```

Download the Pantheon+ catalog and covariance (see `data/README.md`), then
run the numbered scripts in order:

```sh
uv run python scripts/00_data_check.py        # load + Hubble diagram
uv run python scripts/01_forward_model.py     # validate vectorized d_L
uv run python scripts/02_mcmc_baseline.py     # emcee reference posteriors
uv run python scripts/03_train_npe.py         # train NPE deep ensembles
uv run python scripts/04_validate_npe.py      # SBC + coverage
uv run python scripts/05_npe_vs_mcmc.py       # NPE vs MCMC comparison
uv run python scripts/06_model_comparison.py  # Bayes factor + predictive
```

`notebooks/walkthrough.ipynb` is the end-to-end narrative; it loads the
result files and does not retrain.

## Findings

**F1 — A vectorized forward model makes SBI tractable.** Replacing
`scipy.quad` + `np.vectorize` with batched cumulative-trapezoid integration
on a fixed z-grid reproduces the luminosity distance to a max relative
error of **1.6×10⁻⁵ (LCDM) / 1.8×10⁻⁵ (wCDM)** against `scipy.quad`, while
running **~100–300× faster** on a 32-cosmology batch
(`results/01_forward_model_validation.png`). One subtlety mattered:
Pantheon+'s lowest redshift (z ≈ 0.0012) falls in the first grid bin, so the
default grid resolution was raised (1024 → 4096 points) to keep the
low-z interpolation error below 10⁻⁴.

**F2 — The MCMC reference posteriors are trustworthy.** emcee ensemble
sampler on the full-covariance Gaussian likelihood; both models converge
with well-defined integrated autocorrelation times, τ-based burn-in and
thinning (`results/02_traces_*.png`, `02_corner_*.png`). These are the
ground truth the NPE is judged against.

**F3 — The LCDM NPE is calibrated.** SBC (Talts et al. 2018) passes on all
three parameters (KS p = 0.075 / 0.066 / 0.116); coverage curves track the
diagonal (`results/04_sbc_lcdm.png`, `04_coverage_lcdm.png`,
`04_calibration_summary_lcdm.png`). The amortized flow is a faithful
posterior estimator for LCDM.

**F4 — The wCDM NPE is *not* calibrated.** SBC fails on 3 of 4 parameters
(`Omega_Lambda` biased, `Omega_m` and `w0` overconfident; only `H0` passes,
p = 0.28). The 29-bin summary statistic is not a sufficient statistic for
the 4-D posterior — adding the free `w0` overruns the information the
summary carries, and the flow compensates with over-tight, shifted
posteriors (`results/04_sbc_wcdm.png`, `04_calibration_summary_wcdm.png`).
SBC caught this; a posterior-overlay plot alone would not have.

**F5 — NPE and MCMC agree for LCDM, within the expected lossiness gap.**
On the real Pantheon+ data the pooled NPE posterior matches the MCMC
reference to within ~1.3σ of the NPE width on every parameter
(`Omega_m` +0.065 / 1.28σ, `Omega_Lambda` +0.048 / 0.66σ, `H0` −0.27 / 0.86σ;
`results/05_posterior_comparison_lcdm.png`). The residual offset is the
legitimate consequence of NPE conditioning on a lossy 29-bin summary while
MCMC conditions on the full 1701-point vector — `p(θ | summary)` is a
genuinely broader, slightly shifted posterior than `p(θ | full data)`.

**F6 — Model comparison weakly favors LCDM.** Nested sampling (dynesty)
gives log Z = 756.11 ± 0.20 (LCDM) and 755.51 ± 0.21 (wCDM), so
**log BF = ln(Z_wCDM / Z_LCDM) = −0.61 ± 0.29**. On the Kass & Raftery
(1995) scale this is "not worth more than a bare mention": the supernova
data neither demands nor excludes a free dark-energy equation of state
(`results/06_evidence_summary.txt`).

## Methodology

**Forward model.** Vectorized luminosity distance `d_L(z)` for LCDM and
wCDM. Curvature is left free, not fixed flat; the open/flat/closed cases are
handled analytically (`sinh` / identity / `sin`). Cumulative-trapezoid
integration on a fixed z-grid, batched over cosmologies, replaces a
`scipy.quad` Python loop.

**Likelihood and MCMC.** Multivariate Gaussian likelihood with the full
Pantheon+ stat+sys covariance, evaluated through a cached Cholesky factor.
The reference posterior is sampled with emcee's affine-invariant ensemble
sampler; convergence is established via the integrated autocorrelation time.

**NPE.** A masked autoregressive flow (`sbi`) trained single-round and
amortized, as a deep ensemble of K = 5 flows. The 1701-dim observation is
compressed to a 29-bin inverse-variance-weighted Hubble diagram before the
flow; the flow conditions on the summary directly (no embedding network at
this dimensionality).

**Calibration.** SBC rank histograms and empirical-coverage curves, with
test truths drawn from the prior. These are treated as research outputs,
not sanity checks.

**Model comparison.** Bayesian evidence `log Z` for each model via dynesty
nested sampling on the analytic likelihood, combined into a Bayes factor.

## What I learned

**Shrinkage is not bias.** An early "oracle" recovery test drew test truths
from the MCMC chain and saw posterior means regress toward the prior — and
read that as a training bias. It is not: the posterior *mean* is a shrinkage
estimator, and for a weakly-constrained parameter it correctly regresses
toward the prior. Testing recovery on truths that are not prior-distributed
builds that shrinkage straight into the metric. Drawing truths from the
prior removed the confound and the apparent "+0.08 bias" vanished
(`mean_bias` dropped to ~0.003).

**SBC is the right calibration test — recovery slope is not.** A
posterior-mean-vs-truth slope below 1 measures *parameter identifiability*
(how much the data constrains the parameter), not calibration. SBC, by
construction, is insensitive to identifiability: it can pass cleanly even
for a near-unconstrained parameter. Chasing the slope wasted effort; SBC
gave the answer directly.

**Embedding networks are for high-dimensional inputs only.** A learned
embedding net is the right move for a raw 1701-dim observation. For a
29-dim summary it is a ReLU re-expansion that adds parameters and washes
out the weak curvature signal — counterproductive. The fix was to make the
embedding conditional on input dimensionality.

**The summary is the real bottleneck.** Four interventions (raw input,
binned summary, 5× simulation budget, removing the embedding) all left the
LCDM/wCDM behaviour essentially unchanged, because none of them addressed
the actual limit: whether the summary statistic is *sufficient*. It is good
enough for the 3-D LCDM posterior and not good enough for the 4-D wCDM one.
In SBI the choice of summary statistic is a first-class modelling decision,
not preprocessing.

**A good-looking fit does not certify a posterior.** The wCDM
posterior-predictive Hubble-diagram fit looks fine; the wCDM posterior is
still miscalibrated. Calibration has to be measured separately.

## Limitations and caveats

- **Diagonal approximation in the summary.** The 29-bin summary uses
  inverse-variance weights from the *diagonal* of the covariance. The full
  covariance is still used for the MCMC and nested-sampling likelihoods, but
  the NPE's summary discards off-diagonal information.
- **The wCDM NPE is not usable.** F4 is a negative result, reported as such.
  A sufficient (or richer) summary, or conditioning on the full data with a
  larger simulation budget, would be the next step.
- **H0 is on the SH0ES scale.** The distance moduli are `MU_SH0ES`; the
  absolute `H0` inherits the Cepheid calibration of the SH0ES ladder. The
  posterior on `H0` is conditional on that calibration, not independent of it.
- **No holdout evaluation.** NPE calibration is checked on simulated data;
  the headline posterior is on the single real Pantheon+ observation. There
  is no second real dataset to test out-of-distribution behaviour.
- **Gaussian likelihood.** Outliers or non-Gaussian residuals are not
  modelled. The simulator's noise model is exactly the assumed likelihood,
  so the SBI and MCMC share that assumption.
- **MCMC is fast here.** This problem has a tractable likelihood, so MCMC is
  both available and correct — the amortization argument for SBI matters
  more when MCMC is slow or impossible. The contribution here is the
  validation methodology, demonstrated on a problem where the answer is
  checkable.

## Repository layout

See `CLAUDE.md` for the full module map and conventions.
`docs/writeup.md` is the longer-form research note.

## References

See `CLAUDE.md` for the references list.

## License

MIT. Moritz Heidtmann, 2026.
