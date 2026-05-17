"""Tests for cosmo_sbi.cosmology.

Validate the vectorized luminosity-distance routine against a slow
scipy.integrate.quad reference on a sample of (theta, z) pairs covering
all three geometry branches (open, closed, flat).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from cosmo_sbi.cosmology import C_KMS, hubble_param, luminosity_distance


def _dl_reference(z: float, Om: float, OL: float, H0: float, w0: float | None) -> float:
    """Reference implementation: scipy.quad + analytic geometry. Slow."""
    Ok = 1.0 - Om - OL

    def E(zp):
        matter = Om * (1.0 + zp) ** 3
        curv = Ok * (1.0 + zp) ** 2
        if w0 is None:
            dark = OL
        else:
            dark = OL * (1.0 + zp) ** (3.0 * (1.0 + w0))
        return np.sqrt(matter + curv + dark)

    integral, _ = quad(lambda zp: 1.0 / E(zp), 0.0, z)
    if Ok > 0:
        comov = np.sinh(np.sqrt(Ok) * integral) / np.sqrt(Ok)
    elif Ok < 0:
        comov = np.sin(np.sqrt(-Ok) * integral) / np.sqrt(-Ok)
    else:
        comov = integral
    d_L_mpc = C_KMS * (1.0 + z) * comov / H0
    return d_L_mpc / 1000.0  # Gpc


@pytest.mark.parametrize(
    "Om,OL,w0,label",
    [
        (0.30, 0.70, None, "lcdm-flat"),
        (0.30, 0.55, None, "lcdm-open"),      # Ok > 0
        (0.30, 0.85, None, "lcdm-closed"),    # Ok < 0
        (0.30, 0.70, -1.0, "wcdm-flat-w-1"),
        (0.30, 0.70, -0.8, "wcdm-flat-w-0.8"),
        (0.30, 0.55, -1.2, "wcdm-open-w-1.2"),
    ],
)
def test_luminosity_distance_against_scipy(Om, OL, w0, label):
    """Vectorized d_L must match scipy.quad to better than 1e-4 relative."""
    z = np.array([0.01, 0.1, 0.5, 1.0, 1.5, 2.0])

    Om_t = torch.tensor([Om])
    OL_t = torch.tensor([OL])
    H0_t = torch.tensor([70.0])
    w0_t = None if w0 is None else torch.tensor([w0])

    dl_vec = luminosity_distance(torch.tensor(z), Om_t, OL_t, H0_t, w0_t)[0].numpy()
    dl_ref = np.array([_dl_reference(zi, Om, OL, 70.0, w0) for zi in z])

    rel_err = np.abs(dl_vec - dl_ref) / dl_ref
    assert rel_err.max() < 1e-4, f"[{label}] max rel err = {rel_err.max():.2e}"


def test_hubble_param_at_z0_equals_H0():
    H0 = torch.tensor([67.0, 70.0, 73.0])
    Om = torch.tensor([0.3, 0.3, 0.3])
    OL = torch.tensor([0.7, 0.7, 0.7])
    H = hubble_param(torch.tensor([0.0]), Om, OL, H0)
    assert torch.allclose(H[:, 0], H0, rtol=1e-6)


def test_lcdm_is_wcdm_with_w_minus_one():
    """LCDM and wCDM(w=-1) must agree to numerical precision."""
    z = torch.linspace(0.01, 2.0, 50)
    Om = torch.tensor([0.3])
    OL = torch.tensor([0.7])
    H0 = torch.tensor([70.0])
    dl_lcdm = luminosity_distance(z, Om, OL, H0, w0=None)
    dl_wcdm = luminosity_distance(z, Om, OL, H0, w0=torch.tensor([-1.0]))
    assert torch.allclose(dl_lcdm, dl_wcdm, rtol=1e-5)


def test_vectorized_shape():
    """Output shape must be (n_theta, n_z)."""
    z = torch.linspace(0.01, 2.0, 100)
    n_theta = 17
    Om = torch.full((n_theta,), 0.3)
    OL = torch.full((n_theta,), 0.7)
    H0 = torch.full((n_theta,), 70.0)
    dl = luminosity_distance(z, Om, OL, H0)
    assert dl.shape == (n_theta, 100)
