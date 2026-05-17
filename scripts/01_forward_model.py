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

Expected wall-clock: ~10-30 s (dominated by the scipy.quad reference
loop over 64 thetas x 1701 redshifts).
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import quad

from cosmo_sbi.cosmology import C_KMS, luminosity_distance
from cosmo_sbi.data import load_pantheon
from cosmo_sbi.priors import prior_lcdm, prior_wcdm
from cosmo_sbi.utils import RESULTS_DIR, set_seed


def _dl_reference_gpc(
    z_obs: np.ndarray, Om: float, OL: float, H0: float, w0: float | None
) -> np.ndarray:
    """Slow reference d_L(z) in Gpc via scipy.quad + analytic geometry.

    Validation tool only — not a runtime path, hence inline here rather
    than in the package.
    """
    Ok = 1.0 - Om - OL

    def E(zp: float) -> float:
        matter = Om * (1.0 + zp) ** 3
        curv = Ok * (1.0 + zp) ** 2
        dark = OL if w0 is None else OL * (1.0 + zp) ** (3.0 * (1.0 + w0))
        return np.sqrt(matter + curv + dark)

    out = np.empty_like(z_obs, dtype=np.float64)
    for i, z in enumerate(z_obs):
        integral, _ = quad(lambda zp: 1.0 / E(zp), 0.0, float(z))
        if Ok > 0:
            comov = np.sinh(np.sqrt(Ok) * integral) / np.sqrt(Ok)
        elif Ok < 0:
            comov = np.sin(np.sqrt(-Ok) * integral) / np.sqrt(-Ok)
        else:
            comov = integral
        d_L_mpc = C_KMS * (1.0 + float(z)) * comov / H0
        out[i] = d_L_mpc / 1000.0  # Gpc
    return out


def _reference_batch(
    z_obs: np.ndarray, theta: np.ndarray, model: str
) -> np.ndarray:
    """scipy reference d_L for a batch of thetas; shape (n_theta, N)."""
    out = np.empty((theta.shape[0], z_obs.shape[0]), dtype=np.float64)
    for j, th in enumerate(theta):
        w0 = None if model == "lcdm" else float(th[3])
        out[j] = _dl_reference_gpc(z_obs, float(th[0]), float(th[1]), float(th[2]), w0)
    return out


def _validate_model(
    name: str, model: str, theta: torch.Tensor, z_obs: torch.Tensor, ax
) -> tuple[float, float, float]:
    """Run vectorized vs reference d_L for one model. Returns
    (max_abs_err, max_rel_err, speedup)."""
    z_np = z_obs.numpy()
    theta_np = theta.numpy()

    Om, OL, H0 = theta[:, 0], theta[:, 1], theta[:, 2]
    w0 = theta[:, 3] if model == "wcdm" else None

    t0 = time.perf_counter()
    dl_vec = luminosity_distance(z_obs, Om, OL, H0, w0).numpy()
    t_vec = time.perf_counter() - t0

    t0 = time.perf_counter()
    dl_ref = _reference_batch(z_np, theta_np, model)
    t_ref = time.perf_counter() - t0

    abs_err = np.abs(dl_vec - dl_ref)
    rel_err = abs_err / np.abs(dl_ref)
    max_abs = float(abs_err.max())
    max_rel = float(rel_err.max())
    speedup = t_ref / t_vec

    print(f"\n[{name}]  ({model}, n_theta={theta.shape[0]}, N={z_obs.shape[0]})")
    print(f"  vectorized: {t_vec * 1e3:.2f} ms   reference: {t_ref * 1e3:.2f} ms")
    print(f"  max abs error: {max_abs:.3e} Gpc")
    print(f"  max rel error: {max_rel:.3e}")

    if not max_rel < 1e-4:
        idx = np.unravel_index(np.argmax(rel_err), rel_err.shape)
        ti, zi = idx
        print(
            f"  WORST CASE: theta={theta_np[ti]}, z={z_np[zi]:.5f}, "
            f"vectorized={dl_vec[ti, zi]:.6f}, reference={dl_ref[ti, zi]:.6f}"
        )
        raise AssertionError(
            f"[{name}] max relative error {max_rel:.3e} exceeds 1e-4 tolerance."
        )

    # Plot relative error vs z for 5 randomly selected thetas.
    pick = np.random.choice(theta.shape[0], size=5, replace=False)
    for ti in pick:
        ax.plot(z_np, rel_err[ti], lw=0.8, alpha=0.8, label=f"theta {ti}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1e-4, color="k", ls="--", lw=1.0, label="1e-4 tol")
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("relative error |d_L,vec - d_L,ref| / d_L,ref")
    ax.set_title(f"{name} ({model})")
    ax.legend(fontsize=7)

    return max_abs, max_rel, speedup


def main() -> None:
    set_seed(0)

    data = load_pantheon()
    z_obs = data.z
    print(f"Loaded {data.n} Pantheon+ redshifts; "
          f"z range [{float(z_obs.min()):.4f}, {float(z_obs.max()):.4f}].")

    theta_lcdm = prior_lcdm().sample((32,))
    theta_wcdm = prior_wcdm().sample((32,))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    _, rel_lcdm, speed_lcdm = _validate_model(
        "LCDM", "lcdm", theta_lcdm, z_obs, axes[0]
    )
    _, rel_wcdm, speed_wcdm = _validate_model(
        "wCDM", "wcdm", theta_wcdm, z_obs, axes[1]
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "01_forward_model_validation.png"
    fig.savefig(out_path)
    print(f"\nSaved validation figure to {out_path}")

    print("\n=== SUMMARY ===")
    print(f"  LCDM  max rel error {rel_lcdm:.3e}   speedup {speed_lcdm:.1f}x")
    print(f"  wCDM  max rel error {rel_wcdm:.3e}   speedup {speed_wcdm:.1f}x")
    print("  Both models pass the < 1e-4 tolerance.")


if __name__ == "__main__":
    main()
