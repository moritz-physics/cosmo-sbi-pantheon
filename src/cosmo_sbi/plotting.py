"""Plotting helpers — consistent style across the project.

All figures use a serif font, gridded axes, and a publication-ish
look. Save format defaults to PNG at 200 dpi for fast iteration;
final figures can be re-rendered at 300 dpi for the writeup.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

# Default style
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.size"] = 12
mpl.rcParams["axes.grid"] = True
mpl.rcParams["grid.linewidth"] = 0.5
mpl.rcParams["grid.linestyle"] = "--"
mpl.rcParams["figure.dpi"] = 100
mpl.rcParams["savefig.dpi"] = 200
mpl.rcParams["savefig.bbox"] = "tight"


def plot_hubble_diagram(
    z: np.ndarray,
    mu: np.ndarray,
    mu_err: np.ndarray,
    save_path: Path | None = None,
) -> plt.Figure:
    """Hubble diagram of the Pantheon+ sample with diagonal-error bars.

    Parameters
    ----------
    z, mu, mu_err : 1-D arrays of length N.
    save_path : Path or None
        If provided, save the figure here.
    """
    z = _to_numpy(z)
    mu = _to_numpy(mu)
    mu_err = _to_numpy(mu_err)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(z, mu, yerr=mu_err, fmt=".", ms=2, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("Distance modulus μ")
    ax.set_title("Pantheon+")

    if save_path is not None:
        fig.savefig(save_path)
    return fig


def plot_corner_overlay(
    samples_list: list[np.ndarray],
    labels: list[str],
    param_names: list[str],
    save_path: Path | None = None,
):
    """Overlay corner plot for two or more posterior sample sets.

    Use case: NPE posterior overlaid on the MCMC reference.

    Parameters
    ----------
    samples_list : list of arrays of shape (n_samples, D)
        One entry per posterior to overlay.
    labels : list of str, same length
        Legend labels.
    param_names : list of str of length D
        Parameter names for axis labels.
    """
    # TODO(claude-code): implement via `corner.corner` with `fig=` reuse
    # for the second and later samples. Color-code by label.
    raise NotImplementedError


def plot_sbc_ranks(
    ranks: np.ndarray,
    param_names: list[str],
    n_bins: int = 30,
    save_path: Path | None = None,
):
    """SBC rank histograms — one panel per parameter.

    Under a correctly calibrated posterior, ranks are uniform on
    [0, n_posterior_samples - 1]. Deviations indicate miscalibration:
        U-shape: posterior too narrow (overconfident).
        Inverted-U: posterior too wide (underconfident).
        Sloped:   biased posterior mean.
    """
    # TODO(claude-code): one subplot per parameter; histogram of ranks
    # with the expected uniform band overlaid (n_sims / n_bins +/- sqrt(...)).
    raise NotImplementedError


def plot_coverage(
    nominal: np.ndarray,
    empirical: np.ndarray,
    param_names: list[str],
    save_path: Path | None = None,
):
    """Coverage curves: empirical coverage at nominal credible levels.

    Diagonal = perfect calibration. Below = under-coverage (posterior
    too narrow); above = over-coverage (too wide).
    """
    # TODO(claude-code): plot nominal vs empirical, one curve per
    # parameter (or one global curve). Diagonal reference line.
    raise NotImplementedError


def plot_posterior_predictive(
    z: np.ndarray,
    mu_obs: np.ndarray,
    mu_err: np.ndarray,
    posterior_predictive: np.ndarray,
    save_path: Path | None = None,
):
    """Posterior predictive check on the Hubble diagram.

    posterior_predictive : array (n_draws, N) of simulated mu values
    drawn theta ~ posterior then mu ~ simulator(theta).

    Plot: data with error bars; posterior predictive 68/95% bands.
    """
    # TODO(claude-code): compute quantiles along axis 0 of
    # posterior_predictive; fill_between for 68/95% bands; overlay data.
    raise NotImplementedError


def _to_numpy(x):
    """Convenience: torch -> numpy if needed."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)
