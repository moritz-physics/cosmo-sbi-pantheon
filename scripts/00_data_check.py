"""00_data_check.py — load Pantheon+ and produce a Hubble diagram.

Run first to confirm:
    * The catalog file is at data/Pantheon+SH0ES.dat (1701 rows).
    * The covariance file is at data/Pantheon+SH0ES_STAT+SYS.cov.
    * The covariance is symmetric and positive-definite.
    * The Cholesky factor caches correctly.

Outputs:
    results/00_hubble_diagram.png
"""

from __future__ import annotations

from cosmo_sbi.data import load_pantheon
from cosmo_sbi.plotting import plot_hubble_diagram
from cosmo_sbi.utils import RESULTS_DIR, set_seed


def main() -> None:
    set_seed(0)
    data = load_pantheon()
    print(f"Loaded {data.n} SNe.")
    print(f"z range: [{float(data.z.min()):.4f}, {float(data.z.max()):.4f}]")
    print(f"mu range: [{float(data.mu.min()):.2f}, {float(data.mu.max()):.2f}]")
    print(f"Covariance shape: {tuple(data.cov.shape)}")
    print(f"Cholesky diag range: [{float(data.cov_chol.diag().min()):.4e}, "
          f"{float(data.cov_chol.diag().max()):.4e}]")

    RESULTS_DIR.mkdir(exist_ok=True)
    plot_hubble_diagram(
        z=data.z.cpu().numpy(),
        mu=data.mu.cpu().numpy(),
        mu_err=data.mu_err_diag.cpu().numpy(),
        save_path=RESULTS_DIR / "00_hubble_diagram.png",
    )
    print(f"Saved Hubble diagram to {RESULTS_DIR / '00_hubble_diagram.png'}")


if __name__ == "__main__":
    main()
