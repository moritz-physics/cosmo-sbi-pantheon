"""04_validate_npe.py — SBC and coverage on simulated test data.

Both diagnostics are per-ensemble-member. If members disagree about
calibration (some calibrated, some not), report that — it's a finding,
not a problem.

Outputs:
    results/04_sbc_lcdm.png, 04_sbc_wcdm.png
    results/04_coverage_lcdm.png, 04_coverage_wcdm.png
    stdout: rank uniformity test statistics, coverage table
"""

from __future__ import annotations

from cosmo_sbi.utils import set_seed


def main() -> None:
    set_seed(0)
    # TODO(claude-code):
    #   1. Load ensembles via load_ensemble for both models.
    #   2. For each model, for each ensemble member:
    #        Run run_sbc(member, prior, simulator).
    #        Aggregate ranks across members (or plot per-member).
    #        Run run_coverage(member, prior, simulator).
    #   3. Plot via plot_sbc_ranks and plot_coverage.
    #   4. Report a uniformity test (KS or chi-squared) on the ranks
    #      and print a calibration verdict per parameter.
    pass


if __name__ == "__main__":
    main()
