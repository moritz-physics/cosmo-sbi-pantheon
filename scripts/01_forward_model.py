"""01_forward_model.py — validate the vectorized d_L against scipy.quad.

The vectorized cumulative-trapezoid implementation replaces the
scipy.quad + np.vectorize bottleneck from the prior work. Before
trusting it, validate against the slow reference on a sample of
(theta, z) pairs across the prior, for both LCDM and wCDM, for all
three geometry branches (open / closed / flat).

Pass criterion: max relative error < 1e-4 over the sample.

Outputs:
    results/01_forward_model_validation.png
    stdout: max abs error, max rel error, timing comparison
"""

from __future__ import annotations

from cosmo_sbi.utils import RESULTS_DIR, set_seed


def main() -> None:
    set_seed(0)
    # TODO(claude-code):
    #   1. Load Pantheon zHD as z_obs.
    #   2. Sample, say, 64 thetas from each prior (LCDM, wCDM).
    #   3. Compute d_L via cosmology.luminosity_distance (vectorized).
    #   4. Compute d_L via a slow reference that uses scipy.integrate.quad
    #      inside a Python loop — define inline here, do NOT add it to the
    #      package (it's a validation tool, not a runtime path).
    #   5. Compare elementwise. Plot (z_obs, relative error) for a few
    #      sampled thetas, one panel per geometry branch.
    #   6. Time both and print speedup factor.
    #   7. Assert max relative error < 1e-4; if it fails, raise loudly.
    pass


if __name__ == "__main__":
    main()
