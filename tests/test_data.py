"""Tests for cosmo_sbi.data.

These tests require the Pantheon+ data files to be present. They will
be skipped if missing. CI without the data simply doesn't run them.
"""

from __future__ import annotations

import pytest
import torch

from cosmo_sbi.data import load_pantheon
from cosmo_sbi.utils import DATA_DIR

DATA_FILES = [
    DATA_DIR / "Pantheon+SH0ES.dat",
    DATA_DIR / "Pantheon+SH0ES_STAT+SYS.cov",
]

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in DATA_FILES),
    reason="Pantheon+ data not present; see data/README.md",
)


@pytest.fixture(scope="module")
def data():
    return load_pantheon()


def test_n_supernovae(data):
    assert data.n == 1701


def test_z_in_reasonable_range(data):
    assert float(data.z.min()) > 0.0
    assert float(data.z.max()) < 3.0  # Pantheon+ tops out around 2.3


def test_covariance_shape(data):
    assert data.cov.shape == (data.n, data.n)
    assert data.cov_chol.shape == (data.n, data.n)


def test_covariance_symmetric(data):
    diff = (data.cov - data.cov.T).abs().max()
    assert diff < 1e-6, f"covariance not symmetric: max diff = {diff:.2e}"


def test_covariance_psd(data):
    eigvals = torch.linalg.eigvalsh(data.cov)
    assert float(eigvals.min()) > 0, f"min eigenvalue = {float(eigvals.min()):.2e}"


def test_cholesky_reproduces_cov(data):
    reconstructed = data.cov_chol @ data.cov_chol.T
    diff = (reconstructed - data.cov).abs().max()
    assert diff < 1e-4, f"L L.T != C: max diff = {diff:.2e}"
