"""Simulate and evaluate perturbational validity across participant models.

The package extends the MATLAB prototype of the simulation. Standard
deviations are sample estimates, and indices are zero-based unless a field
documents otherwise. The primary pipeline seeds its random streams with
integers, and the repeated-run analyses derive theirs from the run seed and
purpose.

Every reported default lives in `config.py`. The generating system and its
integration are in `dynamics.py`, the shared network and baseline in `model.py`,
the metrics in `metrics.py` and `evaluate.py`, the robustness sweeps in
`robustness.py`, and the figure layouts in `figures.py`.
"""

from .config import (
    DEFAULT_CONFIG,
    DEFAULT_NET,
    DEFAULT_OPT,
    DEFAULT_PALETTE,
    METRIC_NAMES,
    Config,
    NetConfig,
    OptConfig,
    Palette,
)

__all__ = [
    "Config",
    "NetConfig",
    "OptConfig",
    "Palette",
    "DEFAULT_CONFIG",
    "DEFAULT_NET",
    "DEFAULT_OPT",
    "DEFAULT_PALETTE",
    "METRIC_NAMES",
]
