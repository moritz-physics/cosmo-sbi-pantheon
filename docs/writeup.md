# cosmo-sbi-pantheon: research note

## Abstract

We apply simulation-based inference — specifically amortized Neural
Posterior Estimation (NPE) with a conditional normalizing flow — to estimate
cosmological parameters from the Pantheon+ Type Ia supernova compilation,
for both the 3-parameter LCDM and 4-parameter wCDM models. The flow is
trained on a binned summary of the Hubble diagram and validated against an
emcee MCMC reference posterior on the analytic Gaussian likelihood. The
central result is methodological: the LCDM flow passes simulation-based
calibration (SBC) and reproduces the MCMC posterior within the gap expected
from a lossy summary statistic, whereas the wCDM flow fails SBC on three of
four parameters — the summary is not sufficient for the higher-dimensional
posterior. A dynesty nested-sampling Bayes factor weakly favors LCDM
(log BF = −0.61 ± 0.29). The project demonstrates that in SBI the
calibration check is the deliverable, not a formality.

## Background and motivation

The forward problem of supernova cosmology maps cosmological parameters to a
Hubble diagram: parameters θ set the expansion history H(z), which sets the
luminosity distance d_L(z), which sets the distance modulus μ(z). The
inverse problem — data → posterior over θ — is classically solved by MCMC on
a tractable Gaussian likelihood, and for this dataset that works well.

Why bring SBI to a problem MCMC already solves? Two reasons. First,
amortization: once trained, an NPE returns the posterior for any
hypothetical dataset in a single forward pass, which matters for
survey-design and coverage studies. Second, the framework generalizes to
intractable likelihoods (CMB foregrounds, galaxy-survey systematics) where
MCMC is not available. The honest framing is that this project validates
the SBI *methodology* on a problem where the answer is independently
checkable.

This work is also a deliberate contrast to prior work by the author, two
years earlier, in a separate repository: there an MLP was trained as a
forward-model *emulator* for d_L(θ, z), and hand-rolled Metropolis–Hastings
was run on the emulated likelihood. That approach accelerates the forward
model; this one estimates the posterior directly. Same data, fundamentally
different role for the neural network — the emulator approximates the
physics, the flow approximates the answer.

## Methods

### Data and likelihood

The Pantheon+ compilation (Scolnic et al. 2022; Brout et al. 2022) provides
1701 spectroscopically confirmed Type Ia supernovae, each with a
Hubble-diagram redshift `zHD` and a distance modulus `MU_SH0ES`. The
likelihood is multivariate Gaussian with the full stat+sys covariance
matrix C:

    log L = −½ rᵀ C⁻¹ r + const,  r = μ_obs − μ_model(θ).

Using only the diagonal of C is the most common methodological error in
beginner cosmology fits — the off-diagonal terms encode correlated
systematics, and dropping them silently underestimates parameter
uncertainties. C enters every likelihood evaluation through a cached
Cholesky factor, so each evaluation is a single triangular solve.

### Forward model

The luminosity distance is computed vectorized over a batch of cosmologies.
Curvature is left free: Ω_k = 1 − Ω_m − Ω_Λ may be positive, negative, or
zero, and the comoving-distance map is the corresponding `sinh` / identity /
`sin` branch, selected branch-free with `torch.where`. The comoving integral
∫dz/H(z) is evaluated by cumulative-trapezoid integration on a fixed z-grid
and interpolated to the observed redshifts. This replaces a `scipy.quad`
Python loop and is ~100–300× faster on a batch — essential, since NPE needs
10⁴–10⁵ forward evaluations. The grid resolution (4096 points) is set by the
requirement that the lowest Pantheon+ redshift, z ≈ 0.0012, which lies in
the first grid cell, still be interpolated to better than 10⁻⁴.

### MCMC reference (emcee)

The reference posterior is sampled with emcee's affine-invariant ensemble
sampler on the analytic likelihood. Convergence is established rather than
assumed: the integrated autocorrelation time τ is measured, burn-in of 2τ is
discarded, and the chain is thinned by τ/2. Both LCDM and wCDM chains
converge with τ well-defined and tens of thousands of effective samples.

### Neural posterior estimation

The flow is a masked autoregressive flow (MAF) trained with the `sbi`
package, single-round and amortized, as a deep ensemble of K = 5 flows with
independent seeds; the spread between members estimates the flow's epistemic
uncertainty. The 1701-dimensional observation is first compressed to a
29-bin inverse-variance-weighted Hubble diagram — a raw 1701-dim conditioning
input is unlearnable at a 10⁴ simulation budget. A small feed-forward
embedding network processes the 29-bin summary before it conditions the
flow; an earlier slope-based diagnostic suggested it was unnecessary at
this dimensionality, but SBC shows it measurably improves calibration, so
it is kept on by default (see Finding F7).

### Validation

Calibration is checked, not assumed. Simulation-based calibration (Talts et
al. 2018) draws θ from the prior, simulates, and ranks the truth within the
posterior samples; correct calibration produces uniform rank histograms,
tested with a Kolmogorov–Smirnov statistic. Coverage curves (Hermans et al.
2021) compare empirical to nominal credible levels. Both are run on a single
ensemble member. An additional posterior-recovery ("oracle") test is run
with truths drawn from the prior — an earlier version drawing truths from
the MCMC chain conflated posterior shrinkage with bias, and the prior-drawn
version removes that confound.

### Model comparison

The Bayesian evidence log Z is computed for each model with dynesty nested
sampling on the analytic likelihood (500 live points). The flow is not used
here — evidence from a normalizing flow requires extra machinery (learned
ratio estimation), and we want the gold-standard reference. The Bayes factor
log BF = ln(Z_wCDM / Z_LCDM) is interpreted on the Kass & Raftery (1995)
scale. The SBI-native alternative — neural ratio estimation for the model
index — is noted as future work.

## Findings

**F1.** The vectorized forward model matches `scipy.quad` to a maximum
relative error of 1.6–1.8×10⁻⁵ across all geometry branches, ~100–300×
faster on a batch.

**F2.** The emcee reference posteriors for both models converge with
well-defined autocorrelation times and τ-based burn-in.

**F3.** The LCDM NPE is calibrated: SBC passes on all three parameters
(KS p = 0.075 / 0.066 / 0.116) and coverage curves track the diagonal.

**F4.** The wCDM NPE is not calibrated: SBC fails on three of four
parameters. The 29-bin summary is not a sufficient statistic for the 4-D
posterior; the flow becomes overconfident and biased.

**F5.** For LCDM, the NPE posterior matches the MCMC reference to within
~1.3σ of the NPE width on every parameter. The residual offset is the
expected consequence of the summary being lossy: p(θ | summary) is a
genuinely broader, slightly shifted posterior than p(θ | full data).

**F6.** Nested sampling gives log Z = 756.11 ± 0.20 (LCDM) and
755.51 ± 0.21 (wCDM), so log BF = −0.61 ± 0.29 — "not worth more than a
bare mention" on the Kass–Raftery scale. The supernova data neither demands
nor excludes w₀ ≠ −1.

**F7.** The embedding network applied to the 29-bin summary measurably
improves calibration. Retraining without it drops LCDM from 3/3 to 1/3
parameters passing SBC (KS p falls to 0.006 / 0.036 / 0.052), with clear
overconfidence spikes in the rank histograms. An earlier parameter-recovery
*slope* diagnostic had suggested the embedding was unnecessary; SBC — the
test of calibration rather than identifiability — overruled it. The
embedding is kept on by default.

## Limitations and honest caveats

The 29-bin summary uses inverse-variance weights from the diagonal of the
covariance only; the full covariance is retained for the MCMC and
nested-sampling likelihoods but not for the NPE's summary. The wCDM NPE is a
negative result and should not be used as-is. H₀ is on the SH0ES distance
scale and inherits its Cepheid calibration. NPE calibration is checked on
simulated data only — there is no second real dataset for an
out-of-distribution test. The Gaussian-likelihood assumption is shared by
the simulator and the MCMC, so the NPE-vs-MCMC comparison cannot detect
likelihood misspecification. Finally, MCMC is fast and correct on this
problem; the amortization argument for SBI is stronger where the likelihood
is intractable, so the contribution here is the validation methodology
demonstrated on a checkable problem.

## What I learned

**Shrinkage is not bias.** A posterior mean is a shrinkage estimator;
testing recovery against truths that are not prior-distributed builds that
shrinkage into the metric and looks like bias. Drawing truths from the prior
removes the confound.

**SBC is the calibration test; recovery slope is not.** A
posterior-mean-vs-truth slope below 1 measures how strongly the data
constrains a parameter — identifiability — not whether the posterior width
is correct. SBC is insensitive to identifiability and answers the
calibration question directly. Two project decisions were initially read off
the slope and were both wrong; SBC corrected both. The sharpest case is the
embedding network (F7): the slope diagnostic recommended removing it, SBC
showed that removing it breaks calibration, and SBC was right. The general
lesson — pick the diagnostic that measures the quantity you actually care
about — outlived every specific architecture decision in the project.

**The summary statistic is a first-class modelling decision.** Several
interventions left the LCDM/wCDM behaviour unchanged because none addressed
sufficiency. The summary is good enough for LCDM and not for wCDM, and that
distinction — not architecture or budget — is the real result.

**A good-looking fit does not certify a posterior.** The wCDM
posterior-predictive Hubble-diagram fit looks fine while the posterior is
miscalibrated. Calibration must be measured on its own.

## References

Inherited from `CLAUDE.md`: Cranmer et al. (2020); Papamakarios et al.
(2021); Tejero-Cantero et al. (2020); Talts et al. (2018); Hermans et al.
(2021); Scolnic et al. (2022); Brout et al. (2022); Foreman-Mackey et al.
(2013); Speagle (2020); Lakshminarayanan et al. (2017); Kass & Raftery
(1995).
