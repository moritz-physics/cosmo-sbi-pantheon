"""Tests for cosmo_sbi.priors."""

from __future__ import annotations

import torch

from cosmo_sbi.priors import (
    PARAM_NAMES_LCDM,
    PARAM_NAMES_WCDM,
    PRIOR_HIGH_LCDM,
    PRIOR_HIGH_WCDM,
    PRIOR_LOW_LCDM,
    PRIOR_LOW_WCDM,
    log_prior,
    prior_lcdm,
    prior_wcdm,
)


def test_dim_lcdm():
    assert len(PARAM_NAMES_LCDM) == 3
    assert PRIOR_LOW_LCDM.shape == (3,)
    assert PRIOR_HIGH_LCDM.shape == (3,)


def test_dim_wcdm():
    assert len(PARAM_NAMES_WCDM) == 4
    assert PRIOR_LOW_WCDM.shape == (4,)
    assert PRIOR_HIGH_WCDM.shape == (4,)


def test_low_below_high():
    assert (PRIOR_LOW_LCDM < PRIOR_HIGH_LCDM).all()
    assert (PRIOR_LOW_WCDM < PRIOR_HIGH_WCDM).all()


def test_sample_in_bounds():
    p = prior_lcdm()
    s = p.sample((1000,))
    assert (s >= PRIOR_LOW_LCDM).all()
    assert (s <= PRIOR_HIGH_LCDM).all()


def test_log_prior_finite_inside():
    inside = torch.tensor([0.3, 0.7, 70.0])
    lp = log_prior(inside, "lcdm")
    assert torch.isfinite(lp).all()


def test_log_prior_neg_inf_outside():
    outside = torch.tensor([1.0, 0.7, 70.0])   # Omega_m way above prior
    lp = log_prior(outside, "lcdm")
    assert lp.item() == float("-inf")


def test_log_prior_unknown_model():
    import pytest
    with pytest.raises(ValueError):
        log_prior(torch.tensor([0.3, 0.7, 70.0]), "wrong")
