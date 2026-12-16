import numpy as np
from scipy.optimize import minimize_scalar


def nll(logits, y, T=1.0):
    z = logits / T
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_temperature(logits, y):
    """Single temperature that minimises binary cross-entropy."""
    return float(minimize_scalar(lambda T: nll(logits, y, T), bounds=(0.3, 5), method="bounded").x)


def expected_calibration_error(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ids = np.digitize(p, edges[1:-1])
    return float(sum(abs(p[ids == b].mean() - y[ids == b].mean()) * (ids == b).mean()
                     for b in range(bins) if (ids == b).any()))
