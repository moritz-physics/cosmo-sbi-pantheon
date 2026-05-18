# cosmo-sbi-pantheon

Estimating cosmological parameters from supernova data with a neural
network — and, more importantly, **checking whether that network can be
trusted.**

This project takes the Pantheon+ catalogue of 1701 Type Ia supernovae and
infers the parameters of two cosmological models (LCDM and wCDM). It does
the inference three ways — a classical MCMC, a neural network (an
*amortized normalizing flow*), and a nested-sampling model comparison — and
then runs formal calibration tests to decide whether the neural network's
answer is actually reliable. For one model it is; for the other it is not,
and the project says so plainly.

---

## Background: the ideas, in plain terms

If you are not a statistician, read this section first — the rest of the
README assumes it.

**The problem.** A supernova's brightness tells us its distance; its
redshift tells us how fast the universe was expanding when the light left.
Plotting distance against redshift for many supernovae gives the *Hubble
diagram*, whose shape is set by a handful of cosmological numbers — how much
matter the universe contains (`Omega_m`), how much dark energy
(`Omega_Lambda`), how fast it expands today (`H0`), and optionally how
"springy" the dark energy is (`w0`). We observe the diagram and want to
work backwards to those numbers. That backwards step is the *inverse
problem*.

**The posterior.** The answer to an inverse problem is never a single value
— it is a *probability distribution* over the parameters, called the
**posterior**. It says "given the data, the parameter is probably around
here, with this much uncertainty." Everything in this project is about
computing posteriors and checking them.

**MCMC — the classical method.** Markov Chain Monte Carlo is a
well-established algorithm that draws samples from the posterior by taking a
guided random walk through parameter space. It is slow-ish but, run
carefully, correct. Here it is our **reference** — the trusted answer the
neural network is judged against. We use the `emcee` implementation.

**Normalizing flows and NPE — the neural method.** A *normalizing flow* is a
neural network that represents a probability distribution and can be
trained to match a target. **Neural Posterior Estimation (NPE)** trains such
a flow to output the posterior directly: you simulate many (parameters →
fake data) pairs, show them to the flow, and it learns the parameters →
posterior mapping. The payoff is *amortization* — once trained, it returns
the posterior for any new dataset in a single fast pass, with no new MCMC
run. This is the "SBI" (simulation-based inference) part of the project.

**Why calibration matters.** A trained flow always *produces* a posterior —
but a wrong one is dangerous, because it looks just as confident as a right
one. So we test it. The key test is **SBC (Simulation-Based Calibration)**:
generate data from known parameter values, ask the flow for its posterior,
and check that the true value lands inside the flow's, say, 70% credible
interval about 70% of the time. If the flow is *overconfident* its intervals
are too narrow and the truth falls outside too often; if *underconfident*,
the reverse. A second test, the **coverage curve**, plots this check at
every confidence level at once. These tests are the heart of the project.

**Bayes factor — comparing models.** To ask "does the data prefer the
simpler LCDM model or the more flexible wCDM model?" we compute each model's
*evidence* (the total probability it assigns to the observed data) and take
the ratio. The log of that ratio is the **log Bayes factor**. A built-in
"Occam penalty" makes a model pay for extra parameters it does not need. We
compute the evidence with the `dynesty` nested-sampling package.

---

## Quick start

```sh
git clone <repo-url> cosmo-sbi-pantheon
cd cosmo-sbi-pantheon
uv sync
```

Download the Pantheon+ catalogue and covariance (see `data/README.md`), then
run the numbered scripts in order:

```sh
uv run python scripts/00_data_check.py        # load data + draw the Hubble diagram
uv run python scripts/01_forward_model.py     # check the fast distance calculation
uv run python scripts/02_mcmc_baseline.py     # MCMC reference posteriors
uv run python scripts/03_train_npe.py         # train the neural posterior (NPE)
uv run python scripts/04_validate_npe.py      # SBC + coverage calibration tests
uv run python scripts/05_npe_vs_mcmc.py       # compare NPE against MCMC
uv run python scripts/06_model_comparison.py  # Bayes factor + predictive check
```

`notebooks/walkthrough.ipynb` tells the whole story end to end with the
figures; it loads the saved results and does not retrain anything.

---

## Findings

Each finding points to the figure or file that backs it.

**F1 — A fast forward model makes the neural approach possible.** Training a
flow needs ~10⁴–10⁵ simulated Hubble diagrams. Computing each one the
textbook way (`scipy.quad` numerical integration in a Python loop) is far
too slow. Replacing it with a vectorized, batched integration reproduces the
distance to a maximum relative error of **1.6×10⁻⁵** while running
**~100–300× faster** (`results/01_forward_model_validation.png`).

**F2 — The MCMC reference is trustworthy.** Both models' MCMC chains are
checked for convergence (well-defined autocorrelation time, burn-in
discarded) before being used as the ground truth
(`results/02_traces_*.png`, `02_corner_*.png`).

**F3 — The LCDM neural posterior is calibrated.** SBC passes on all three
parameters (the rank histograms are statistically flat, KS p-values
0.075 / 0.066 / 0.116 — all above the 0.05 "fail" line) and the coverage
curves track the ideal diagonal (`results/04_sbc_lcdm.png`,
`04_coverage_lcdm.png`, `04_calibration_summary_lcdm.png`). For LCDM, the
neural network's posterior can be trusted.

**F4 — The wCDM neural posterior is *not* calibrated.** With the extra
parameter `w0`, SBC fails on three of four parameters — the flow's
posteriors come out too narrow (overconfident) and shifted. The 29-number
summary the flow sees simply does not carry enough information to pin down a
4-parameter posterior (`results/04_sbc_wcdm.png`,
`04_calibration_summary_wcdm.png`). This is a genuine negative result,
reported as such — and SBC is what caught it; the posterior plot alone
looked fine.

**F5 — For LCDM, the neural posterior agrees with MCMC.** On the real
Pantheon+ data the two methods agree to within ~1.3 standard deviations on
every parameter (`results/05_posterior_comparison_lcdm.png`). The small
remaining offset is expected: the flow sees a compressed 29-number summary
of the data while MCMC sees all 1701 points, so the flow's posterior is
legitimately a little broader — an information-loss effect, not an error.

**F6 — The data weakly prefers the simpler model.** Nested sampling gives a
log Bayes factor **ln(Z_wCDM / Z_LCDM) = −0.61 ± 0.29**. On the standard
Kass & Raftery (1995) scale this is "not worth more than a bare mention":
the supernova data neither demands nor rules out a free dark-energy
equation of state (`results/06_evidence_summary.txt`).

**F7 — The embedding network improves calibration — and the right test
caught that.** The flow first passes the observation through a small
"embedding" network. An earlier diagnostic (a parameter-recovery *slope*)
suggested this network was unnecessary for the 29-number summary. But when
the flow is retrained *without* it, SBC degrades sharply — LCDM drops from
3/3 parameters passing to 1/3 (KS p-values fall to 0.006 / 0.036 / 0.052),
the histograms developing clear overconfidence spikes
(`results/04_sbc_lcdm.png` vs `04_sbc_lcdm_no_embedding.png`). The embedding
stays. The lesson: the recovery-slope diagnostic measured the wrong thing;
SBC measured calibration directly and gave the correct verdict.

---

## Methodology

**Forward model.** The luminosity distance `d_L(z)` is computed for LCDM and
wCDM, vectorized over a batch of cosmologies. Spatial curvature is left free
(not fixed to flat), with the open/flat/closed geometries handled
analytically. A fixed-grid cumulative-trapezoid integration replaces the
slow `scipy.quad` loop.

**Likelihood and MCMC.** The likelihood is a multivariate Gaussian using the
*full* Pantheon+ statistical+systematic covariance matrix (not just the
per-supernova error bars), entered through a cached Cholesky factor. The
reference posterior is sampled with `emcee`; convergence is established via
the integrated autocorrelation time.

**Neural posterior estimation.** A masked autoregressive flow (via the `sbi`
package), trained once and amortized, as an ensemble of K = 5 flows with
different random seeds (the spread between them is an uncertainty estimate).
The 1701-point observation is compressed to a 29-bin
inverse-variance-weighted Hubble diagram before the flow; a small embedding
network then processes that summary (see F7).

**Calibration.** SBC rank histograms and empirical-coverage curves, with
test parameter values drawn from the prior. These are treated as primary
results, not sanity checks.

**Model comparison.** Bayesian evidence for each model via `dynesty` nested
sampling on the analytic likelihood, combined into a Bayes factor.

---

## What I learned

**Shrinkage is not bias.** An early test judged the flow by how well its
posterior *mean* recovered known parameter values, using test values taken
from the MCMC posterior. The means came out pulled toward the prior, which
looked like a bug. It is not: a posterior mean is *supposed* to be pulled
toward the prior when the data is weak (this is "shrinkage"), and testing on
values that are themselves not prior-distributed bakes that pull into the
metric. Drawing test values from the prior instead removed the illusion.

**Test the right thing.** A parameter-recovery slope measures how strongly
the data constrains a parameter — not whether the posterior's *width* is
honest. SBC measures the width's honesty directly. Two project decisions
(whether the flow was "biased", whether the embedding network helped) were
initially read off the slope and were both wrong; SBC corrected both. F7 is
the cleanest example: the slope said "drop the embedding", SBC said "keep
it", and SBC was right.

**The summary statistic is a modelling choice.** Compressing the data into a
29-number summary is not mere preprocessing — it sets a ceiling on what any
flow can learn. That ceiling is high enough for the 3-parameter LCDM
posterior and too low for the 4-parameter wCDM one. No amount of architecture
tuning or extra training data fixes that; only a better summary would.

**A good-looking fit does not certify a posterior.** The wCDM model fits the
Hubble diagram fine to the eye, yet its posterior is miscalibrated.
Calibration has to be measured on its own.

---

## Limitations and caveats

- **Diagonal approximation in the summary.** The 29-bin summary weights
  supernovae by their individual error bars only; the full covariance is
  kept for the MCMC and nested-sampling likelihoods, but the flow's summary
  discards the cross-correlations.
- **The wCDM neural posterior is not usable.** F4 is negative. A richer
  summary, or conditioning on the full data with a larger simulation
  budget, would be the next step.
- **H0 is on the SH0ES distance scale.** The distance moduli inherit the
  Cepheid calibration of the SH0ES distance ladder; the `H0` posterior is
  conditional on that calibration.
- **No held-out real data.** Calibration is tested on simulations; the
  headline posterior is the single real Pantheon+ observation. There is no
  second real dataset for an out-of-distribution check.
- **Gaussian likelihood.** Outliers and non-Gaussian residuals are not
  modelled, and the simulator's noise model is exactly the assumed
  likelihood — so the NPE-vs-MCMC comparison cannot detect a misspecified
  likelihood.
- **MCMC is fast here.** Because this problem has a tractable likelihood,
  MCMC is available and correct, so SBI's amortization advantage is not
  itself the point — the contribution is the *validation methodology*,
  demonstrated where the answer can be independently checked.

---

## Repository layout

See `CLAUDE.md` for the full module map and conventions.
`docs/writeup.md` is the longer-form research note;
`notebooks/walkthrough.ipynb` is the guided tour.

## References

See `CLAUDE.md` for the full reference list (Cranmer et al. 2020;
Papamakarios et al. 2021; Talts et al. 2018; Hermans et al. 2021; Scolnic
et al. 2022; Brout et al. 2022; Foreman-Mackey et al. 2013; Speagle 2020;
Kass & Raftery 1995).

## License

MIT. Moritz Heidtmann, 2026.
