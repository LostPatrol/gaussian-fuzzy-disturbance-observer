"""Evaluate causal fits on controlled raw noise and compactly supported model errors."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from channel import (CAP, CENTERS, CHECK_ORDER, ORDER, SHIFT, TIMES, WIDTH, bank,
                     design, fit, gain_weights, quadrature)
from windows import available_windows


ETA = 0.017  # Record-generating translation, between coarse search nodes.
COEFF = np.array([0.065, -0.045, 0.09])  # Used only to generate and score records.
COARSE = np.linspace(-SHIFT, SHIFT, 25)  # Continuous refinement begins from a 0.005 grid.
NOISES = (1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4)
RHO_SWEEP = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)  # Amplitude scan at unit residual curvature.
CURV_SWEEP = (0.25, 0.5, 1., 2., 4., 8., 16.)  # Curvature scan at amplitude 1e-4.
FIT_PAD = 5e-10  # Allowed numerical slack for the achieved raw residual.
SCORE_T = np.linspace(0., 1., 1001)  # Finite evaluation mesh for function errors.


@lru_cache(maxsize=256)
def profile_design(eta):
    """Assemble a shift-specific raw matrix and derivative row for the search."""
    return design(TIMES, CENTERS + eta)


def shifted_fit(y):
    """Refine every sampled local minimum, retaining grid points and endpoints."""
    candidates = {}

    def score(eta):
        """Return and cache the measured profile residual and coefficients at a translation."""
        if eta not in candidates:
            candidates[eta] = fit(profile_design(eta)[0], y)
        return candidates[eta][0]

    scores = [score(eta) for eta in COARSE]
    brackets = [(COARSE[i-1], COARSE[i+1]) for i in range(1, len(COARSE)-1)
                if scores[i] <= min(scores[i-1], scores[i+1])]
    # The continuous minimum can also be in either boundary cell.
    for left, right in [(COARSE[0], COARSE[1]), *brackets, (COARSE[-2], COARSE[-1])]:
        sol = minimize_scalar(score, bounds=(left, right), method="bounded",
                              options={"xatol": 1e-10})
        score(float(sol.x))
    eta = min(candidates, key=lambda e: candidates[e][0])
    return eta, candidates[eta][1]


def noise_pattern(k):
    """Return one deterministic raw sensor-error pattern, indexed from one."""
    i = np.arange(1, len(TIMES)+1)
    return np.cos(2*np.pi*(k*i/19+k/11))


def local_estimate(y, noise, curvature):
    """Choose the two-span backward difference using its noise and bias bound."""
    grid = np.r_[0., y]  # The initial state is exactly known.
    k = np.arange(1, (len(grid)-1)//2+1)
    s = k/len(TIMES)
    decay = np.exp(-s)
    mass = -np.expm1(-s)
    mean_age = 1 - s*decay/mass
    bound = curvature*(mean_age+s/2) + 2*(1+decay)*noise/(mass*s)
    j = np.argmin(bound)
    step, q = k[j], decay[j]
    value = (grid[-1]-(1+q)*grid[-1-step]+q*grid[-1-2*step])/(mass[j]*s[j])
    return value, step


def observations_and_truth():
    """Generate the exact-structure record at a higher integration order than the fits."""
    matrix, q = design(TIMES, CENTERS+ETA, order=CHECK_ORDER)
    assert np.max(np.abs(matrix-profile_design(ETA)[0])) < 2e-13
    return matrix @ COEFF, q @ COEFF, bank(SCORE_T, CENTERS+ETA)[0] @ COEFF


def noise_study(out):
    """Compare calibrated and translated fits with a same-record local estimator."""
    clean, truth, signal = observations_and_truth()
    curvature = CAP*(np.ptp(CENTERS)/WIDTH**2)**2/2  # Analytic common-width bank cap.
    rows = []
    window_rows = []
    times = np.r_[0., TIMES]  # Initial reading is the exactly known compensated state.
    windows = available_windows(times, 1., np.r_[0., np.ones(len(TIMES))])
    equal_windows = [w for w in windows if len(TIMES)-w.middle == w.middle-w.first]
    for noise in NOISES:
        def choose(window):
            """Score a stencil from budgets alone, before any test record is read."""
            return window.bound(noise, curvature)

        equal = min(equal_windows, key=choose)
        best = min(windows, key=choose)
        for k in range(1, 9):
            y = clean + noise*noise_pattern(k)
            local, span = local_estimate(y, noise, curvature)
            samples = np.r_[0., y]
            window_rows.append(dict(N=noise, pattern=k, recent_steps=len(TIMES)-best.middle,
                                    older_steps=best.middle-best.first, equal_steps=len(TIMES)-equal.middle,
                                    equal_bound=choose(equal), optimized_bound=choose(best),
                                    equal_error=abs(equal.estimate(samples)-truth),
                                    optimized_error=abs(best.estimate(samples)-truth)))
            rows.append(dict(N=noise, pattern=k, method="local", estimate=local, terminal_error=abs(local-truth),
                             function_grid_error=np.nan, raw_residual=np.nan, residual_pass=np.nan,
                             shift=np.nan, span_steps=span))
            for method in ("calibrated", "translation"):
                if method == "calibrated":
                    eta = ETA
                    _, coeff = fit(profile_design(eta)[0], y)
                else:
                    eta, coeff = shifted_fit(y)
                matrix, q = design(TIMES, CENTERS+eta, order=CHECK_ORDER)
                res = np.max(np.abs(matrix@coeff-y))
                values = bank(SCORE_T, CENTERS+eta)[0] @ coeff
                rows.append(dict(N=noise, pattern=k, method=method, estimate=q@coeff, terminal_error=abs(q@coeff-truth),
                                 function_grid_error=np.max(np.abs(values-signal)), raw_residual=res,
                                 residual_pass=int(res <= noise+FIT_PAD), shift=eta, span_steps=np.nan,
                                 c1=coeff[0], c2=coeff[1], c3=coeff[2]))
    pd.DataFrame(rows).to_csv(out/"noise_records.csv", index=False)
    pd.DataFrame(window_rows).to_csv(out/"window_designs.csv", index=False)


def bump_samples(rho, curvature, order):
    """Integrate the residual only on its support so small bumps are resolved."""
    ell = np.sqrt(6*rho/curvature)
    center = 1-ell/2
    start = center-ell
    assert start > 0
    nodes, weights = quadrature(order)
    end = np.maximum(TIMES, start)
    half = (end-start)/2
    u = start+half[:, None]*(1+nodes)
    shape = np.maximum(1-((u-center)/ell)**2, 0)**3
    samples = rho*half*np.sum(weights*np.exp(u-TIMES[:, None])*shape, axis=1)
    return samples, -(27/16)*rho/ell


def mismatch_study(out):
    """Vary two residual budgets independently and evaluate a fixed-bank derivative bound."""
    clean, truth, _ = observations_and_truth()
    matrix, q = profile_design(ETA)
    weights = gain_weights(matrix, q)
    gain = np.linalg.norm(weights, 1)
    # On each cell all later prefixes have the same exponential shape.
    cell_mass = -np.expm1(-np.diff(np.r_[0., TIMES]))
    suffix = np.array([weights[j:] @ np.exp(t-TIMES[j:]) for j, t in enumerate(TIMES)])
    kernel_gain = cell_mass @ abs(suffix)
    pd.DataFrame(dict(time=TIMES, raw_weight=weights, cell_mass=cell_mass,
                      signed_cell_weight=suffix)).to_csv(out/"calibrated_weights.csv", index=False)
    operator_norm = -np.expm1(-1.)  # Maximal integral of the positive unit-pole kernel.
    noise = 1e-5
    rows = []
    situations = [("amplitude", rho, 1.) for rho in RHO_SWEEP]
    situations += [("curvature", 1e-4, curvature) for curvature in CURV_SWEEP]
    situations += [("exact", 0., 0.)]
    for sweep, rho, curvature in situations:
        raw, slope = bump_samples(rho, curvature, CHECK_ORDER) if rho else (np.zeros_like(TIMES), 0.)
        if rho:
            assert np.max(np.abs(raw-bump_samples(rho, curvature, ORDER)[0])) < 2e-15
        budget = noise+operator_norm*rho
        for k in range(1, 9):
            y = clean+raw+noise*noise_pattern(k)
            _, coeff = fit(matrix, y)
            res = np.max(np.abs(design(TIMES, CENTERS+ETA, order=CHECK_ORDER)[0] @ coeff-y))
            upper = gain*(res+budget) + 2*np.sqrt(curvature*rho)
            error = abs(q @ coeff - (truth+slope))
            signed_residual = abs(weights @ (y-matrix@coeff))
            signed_upper = signed_residual+noise*gain+rho*kernel_gain+2*np.sqrt(curvature*rho)
            assert error <= signed_upper+1e-10 and signed_upper <= upper+1e-10
            rows.append(dict(scan=sweep, rho=rho, curvature=curvature, pattern=k, N=noise,
                             residual_slope=slope, terminal_error=error, raw_residual=res,
                             residual_pass=int(res<=budget+FIT_PAD), fixed_gain=gain, upper=upper,
                             estimate=q@coeff, c1=coeff[0], c2=coeff[1], c3=coeff[2],
                             signed_residual=signed_residual, kernel_gain=kernel_gain, signed_upper=signed_upper))
    pd.DataFrame(rows).to_csv(out/"mismatch_records.csv", index=False)

