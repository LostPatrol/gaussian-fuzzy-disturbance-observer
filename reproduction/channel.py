"""Raw first-order samples, normalized Gaussian rules, and box-noise estimators."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import roots_legendre, softmax


# All four studies use a unit horizon, unit pole, and zero initial response.
TIMES = np.arange(1, 18) / 17
CENTERS = np.array([0.2, 0.5, 0.8])  # Unshifted count and estimation banks.
WIDTH = 0.30  # Common membership standard deviation.
CAP = 0.1  # Absolute bound on each constant consequent.
SHIFT = 0.06  # Half-width of the admissible common translation interval.
ORDER = 80  # Production Gauss--Legendre order per smooth integration piece.
CHECK_ORDER = 112  # Independent-order check of raw samples.
TOL = 1e-10  # HiGHS primal and dual feasibility tolerances.
OPTIONS = {"primal_feasibility_tolerance": TOL, "dual_feasibility_tolerance": TOL}
ROOT = Path(__file__).resolve().parent  # Standalone replay directory.


def bank(t, centers, widths=WIDTH):
    """Evaluate normalized Gaussian memberships and their time derivatives."""
    offset = np.asarray(t)[..., None] - centers
    phi = softmax(-0.5 * (offset / widths) ** 2, axis=-1)
    scores = -offset / np.square(widths)
    return phi, phi * (scores - np.sum(phi * scores, axis=-1, keepdims=True))


@lru_cache(maxsize=None)
def quadrature(order):
    """Cache Gauss--Legendre nodes on the reference interval."""
    return roots_legendre(order)


def response(times, features, order=ORDER):
    """Integrate all feature columns from zero to each requested raw sample."""
    times = np.asarray(times)
    nodes, weights = quadrature(order)
    half = times[:, None] / 2
    t = half * (nodes + 1)
    return np.einsum("ij,ijk->ik", half * weights * np.exp(t - times[:, None]), features(t))


def design(times, centers, widths=WIDTH, order=ORDER):
    """Return the state observation matrix and the terminal derivative row."""
    return response(times, lambda t: bank(t, centers, widths)[0], order), bank(1., centers, widths)[1]


def optimum(result):
    """Require a successful optimal LP termination."""
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def gain_weights(matrix, task):
    """Solve the raw l1 dual with independent columns in orthonormal coordinates."""
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    if s[-1] <= np.finfo(float).eps * max(matrix.shape) * s[0]:
        raise ValueError("Supply an independent representation of the function space.")
    n = len(matrix)
    x = optimum(linprog(np.ones(2*n), A_eq=np.column_stack((u.T, -u.T)),
                        b_eq=(vh @ task) / s, bounds=(0, None), options=OPTIONS))
    weights = x[:n] - x[n:]
    if np.max(np.abs(matrix.T @ weights - task)) > 2e-9:
        raise ArithmeticError("Dual weights do not reproduce the derivative row.")
    return weights


def fit(matrix, y):
    """Profile the raw maximum residual over the original consequent box."""
    # Recenter at least squares and express corrections in residual-scale units.
    base = np.clip(np.linalg.lstsq(matrix, y, rcond=None)[0], -CAP, CAP)
    rhs = y - matrix @ base
    scale = max(np.max(np.abs(rhs)), 1e-10)
    inequalities = np.column_stack((np.vstack((matrix, -matrix)), -np.ones(2*len(y))))
    bounds = list(zip((-CAP-base)/scale, (CAP-base)/scale)) + [(0., None)]
    x = optimum(linprog([0., 0., 0., 1.], A_ub=inequalities,
                        b_ub=np.r_[rhs, -rhs]/scale, bounds=bounds, options=OPTIONS))
    coeff = np.clip(base + scale*x[:-1], -CAP, CAP)
    return np.max(np.abs(matrix @ coeff - y)), coeff
