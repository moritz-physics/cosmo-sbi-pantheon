"""Utility functions: seeding, device selection, repo paths."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, numpy, and torch RNGs for reproducibility.

    Parameters
    ----------
    seed : int
        Master seed; same value across modules.

    Notes
    -----
    Does not seed emcee or dynesty — those take their own RNG/state
    parameters at construction time; the same `seed` value should be
    passed to them.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_mps: bool = False) -> torch.device:
    """Choose a torch device.

    Order: CUDA > MPS (if ``prefer_mps``) > CPU.

    Default is CPU. For small flows on Pantheon-scale problems, CPU
    is typically faster than MPS due to dispatch overhead; do not
    enable MPS without profiling.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Repo-root-relative paths
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
