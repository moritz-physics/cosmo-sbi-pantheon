"""03_train_npe.py — train NPE deep ensembles for LCDM and wCDM.

K independent flows per model, each on a fresh draw of n_sims
(theta, x) pairs with a distinct seed. Stored as a single NPEEnsemble
pickle per model.

Default K=5, n_sims=10_000. Sweep n_sims in {1k, 10k, 100k} on a
follow-up run if needed for the writeup; 10k is the headline budget.

Outputs:
    results/03_npe_lcdm_ensemble.pkl
    results/03_npe_wcdm_ensemble.pkl
"""

from __future__ import annotations

from cosmo_sbi.utils import RESULTS_DIR, set_seed


def main() -> None:
    set_seed(0)
    # TODO(claude-code):
    #   1. data = load_pantheon().
    #   2. For each model in ("lcdm", "wcdm"):
    #        prior = prior_lcdm() if model == "lcdm" else prior_wcdm()
    #        sim = make_sbi_simulator(data.z, data.cov_chol, model)
    #        ensemble = train_npe_ensemble(sim, prior, model,
    #                       n_sims=10_000, k=5, flow_kind="maf", base_seed=0)
    #        save_ensemble(ensemble, results / f"03_npe_{model}_ensemble.pkl")
    #   3. Print wall-clock per member.
    pass


if __name__ == "__main__":
    main()
