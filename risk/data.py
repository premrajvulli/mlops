"""One synthetic row per release, in time order. No customer or employer records."""

import numpy as np

FEATURES = ["changed_files", "recent_failures", "uncovered_pct", "config_changed"]


def sample(n=3000, seed=42, shift=False):
    rng = np.random.default_rng(seed)
    changes = rng.poisson(42 if shift else 16, n)
    failures = rng.poisson(0.7, n)
    uncovered = rng.integers(0, 51, n)
    config = rng.binomial(1, 0.3, n)
    x = np.column_stack([changes, failures, uncovered, config]).astype(float)
    # All four features are observable before rollout. The label is drawn afterward.
    score = -5 + 0.07 * changes + 1.1 * failures + 0.04 * uncovered + 1.2 * config
    y = rng.binomial(1, 1 / (1 + np.exp(-score)))
    return x, y


def validate(x, y):
    if x.ndim != 2 or x.shape != (len(y), len(FEATURES)) or len(y) < 100:
        raise ValueError("Expected at least 100 rows with four features")
    if not np.isfinite(x).all() or (x < 0).any() or (x[:, 2] > 100).any():
        raise ValueError("Feature out of range")
    if not np.isin(x[:, 3], [0, 1]).all() or set(y) != {0, 1}:
        raise ValueError("Check configuration flag and binary target")


def split(x, y):
    validate(x, y)
    # In a real release log sort by timestamp before slicing and allow for label delay.
    i, j = int(len(y) * 0.6), int(len(y) * 0.8)
    parts = [(x[:i], y[:i]), (x[i:j], y[i:j]), (x[j:], y[j:])]
    if any(len(set(label)) < 2 for _, label in parts):
        raise ValueError("Each split needs both outcomes")
    return parts
