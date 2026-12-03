"""Independently check the count witnesses, primal task gains, residuals, and physical pairs."""

from argparse import ArgumentParser
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import linprog

from channel import CAP, CENTERS, CHECK_ORDER, OPTIONS, ROOT, TIMES, WIDTH, optimum, response
from check_affine17 import check_affine17
from geometry import (ADDED, CENTER_CHANGE, FOUR, OTHER_C, OTHER_W,
                      WIDTH_CHANGE, collision_basis, pair_basis)
from recovery import COEFF, CURV_SWEEP, ETA, FIT_PAD, NOISES, RHO_SWEEP, SCORE_T, noise_pattern


def check_count(out):
    """Integrate the two published disturbances directly with adaptive Gauss--Kronrod quadrature."""
    pair = pd.read_csv(out/"count_pair.csv", float_precision="round_trip")
    records, slopes = [], []
    for row in pair.itertuples():
        centers = CENTERS + row.shift
        coeff = np.array([row.c1, row.c2, row.c3])

        def profile(t):
            """Compute the scalar quotient directly from its numerator and denominator."""
            mu = np.exp(-0.5*((t-centers)/WIDTH)**2)
            return mu @ coeff / mu.sum()

        mu = np.exp(-0.5*((1-centers)/WIDTH)**2)
        mu_prime = mu*(centers-1)/WIDTH**2
        slopes.append((mu_prime @ coeff-profile(1)*mu_prime.sum())/mu.sum())
        samples = [quad(lambda t: np.exp(t-ti)*profile(t), 0, ti,
                        epsabs=1e-14, epsrel=1e-13)[0] for ti in [*FOUR, ADDED]]
        records.append(samples)
    gaps = np.subtract(*records)
    assert max(abs(gaps[:4])) < 2e-14 and abs(gaps[-1]-pair.fifth_state_gap[0]) < 2e-14
    np.testing.assert_allclose(slopes, pair.derivative, atol=1e-14, rtol=0)
    ranks = pd.read_csv(out/"count_designs.csv").set_index("design")
    assert ranks.loc[["calibrated3", "pair4", "pair5"]].values.tolist() == [[3, 3], [4, 5], [5, 5]]
    return max(abs(gaps[:4]))


def check_gains(out):
    """Compare every reported dual gain with the independent primal supremum in QR coordinates."""
    fixed = pd.read_csv(out/"collisions.csv").query("space == 'fixed'")
    pairs = pd.read_csv(out/"collision_pairs.csv")
    assert len(fixed) == 8 and len(pairs) == 72
    max_gap = 0.
    for row in pd.concat([fixed, pairs]).itertuples():
        if row.space == "fixed":
            feature = partial(collision_basis, spacing=row.spacing)
        else:
            feature = partial(pair_basis, spacing=row.spacing, centers=OTHER_C+row.center_index*CENTER_CHANGE,
                              widths=OTHER_W+row.width_index*WIDTH_CHANGE)
        raw = response(TIMES, lambda t: feature(t)[0], CHECK_ORDER)
        q, r = np.linalg.qr(raw, mode="reduced")
        target = np.linalg.solve(r.T, feature(1.)[1])
        x = optimum(linprog(-target, A_ub=np.vstack((q,-q)), b_ub=np.ones(2*len(q)),
                            bounds=(None, None), options=OPTIONS))
        gap = abs(target @ x - row.gain)
        assert gap <= 5e-6 and row.rank == np.linalg.matrix_rank(raw)
        max_gap = max(max_gap, gap)
    return max_gap


def calibrated_features(t, shift):
    """Evaluate the calibration independently from the production softmax routine."""
    mu = np.exp(-0.5*((np.asarray(t)[..., None]-CENTERS-shift)/WIDTH)**2)
    return mu/mu.sum(axis=-1, keepdims=True)


@lru_cache(maxsize=None)
def interval_design(shift):
    """Verify raw observations by a cellwise recurrence using 24 nodes per cell."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    half = 1/(2*len(TIMES))
    u = TIMES[:, None]-half*(1-nodes)
    phi = calibrated_features(u, shift)
    increments = np.einsum("ij,ijk->ik", half*weights*np.exp(u-TIMES[:, None]), phi)
    for i in range(1, len(increments)):
        increments[i] += np.exp(-2*half)*increments[i-1]
    terminal = calibrated_features(1., shift)
    q = terminal*((CENTERS+shift)-terminal@(CENTERS+shift))/WIDTH**2
    return increments, q


@lru_cache(maxsize=None)
def residual_response(rho, curvature):
    """Propagate the known extra disturbance with adaptive quadrature on its support."""
    if not rho:
        return np.zeros(len(TIMES))
    ell = np.sqrt(6*rho/curvature)
    right_center = 1-ell/2
    left = right_center-ell
    return np.array([0. if ti <= left else quad(
        lambda t: np.exp(t-ti)*rho*(1-((t-right_center)/ell)**2)**3,
        left, ti, epsabs=1e-15)[0] for ti in TIMES])


def check_fits(out):
    """Verify all prescribed settings are present and test residuals directly against their budgets."""
    n = pd.read_csv(out/"noise_records.csv")
    for method in ("calibrated", "translation", "local"):
        group = n[n.method == method]
        assert set(group.N) == set(NOISES)
        for _, cases in group.groupby("N"):
            assert sorted(cases.pattern) == list(range(1, 9))
        if method != "local":
            assert np.all(group.raw_residual <= group.N+FIT_PAD) and np.all(group.residual_pass == 1)
    m = pd.read_csv(out/"mismatch_records.csv")
    assert set(m[m.scan == "amplitude"].rho) == set(RHO_SWEEP)
    assert set(m[m.scan == "curvature"].curvature) == set(CURV_SWEEP)
    for _, cases in m.groupby(["scan", "rho", "curvature"]):
        assert sorted(cases.pattern) == list(range(1, 9))
    assert len(m) == 8*(len(RHO_SWEEP)+len(CURV_SWEEP)+1)
    budget = m.N + (1-np.exp(-1))*m.rho
    bound = m.fixed_gain*(m.raw_residual+budget)+2*np.sqrt(m.curvature*m.rho)
    np.testing.assert_allclose(bound, m.upper, atol=1e-13, rtol=0)
    assert np.all(m.raw_residual <= budget+FIT_PAD) and np.all(m.terminal_error <= bound)
    nominal, nominal_q = interval_design(ETA)
    clean = nominal@COEFF
    truth = nominal_q@COEFF
    signal = calibrated_features(SCORE_T, ETA)@COEFF
    for row in n.itertuples():
        record = clean+row.N*noise_pattern(row.pattern)
        if row.method == "local":
            j = int(row.span_steps)
            a = np.exp(-j/len(TIMES))
            values = np.r_[0., record]
            query = (values[-1]-(1+a)*values[-1-j]+a*values[-1-2*j])/((1-a)*j/len(TIMES))
        else:
            check, q = interval_design(row.shift)
            coeff = np.array([row.c1, row.c2, row.c3])
            query = q@coeff
            raw_residual = max(abs(check@coeff-record))
            grid_error = max(abs(calibrated_features(SCORE_T, row.shift)@coeff-signal))
            np.testing.assert_allclose([raw_residual, grid_error], [row.raw_residual, row.function_grid_error],
                                       atol=2e-13, rtol=0)
        np.testing.assert_allclose([query, abs(query-truth)], [row.estimate, row.terminal_error], atol=2e-13, rtol=0)
    for row in m.itertuples():
        record = clean+residual_response(row.rho, row.curvature)+row.N*noise_pattern(row.pattern)
        coeff = np.array([row.c1, row.c2, row.c3])
        query = nominal_q@coeff
        slope = -(27/(16*np.sqrt(6)))*np.sqrt(row.curvature*row.rho)
        np.testing.assert_allclose([query, max(abs(nominal@coeff-record)), abs(query-truth-slope)],
                                   [row.estimate, row.raw_residual, row.terminal_error], atol=2e-13, rtol=0)
    return len(n), len(m)



def check_window_designs(out):
    """Reconstruct all three-point formulas from exactness equations and test quadratic bias."""
    results = pd.read_csv(out/"window_designs.csv", float_precision="round_trip")
    times = np.r_[0., TIMES]
    sensor = np.r_[0., np.ones(len(TIMES))]
    # Column 0 propagates a free initial state. Other columns are exact plant integrals.
    features = np.array([[np.exp(-t), *[quad(lambda u: np.exp(u-t)*u**j, 0., t)[0]
                                         for j in range(3)]] for t in times])
    curvature = CAP*(np.ptp(CENTERS)/WIDTH**2)**2/2
    stencils = []
    for mid in range(1, len(TIMES)):
        for first in range(mid):
            ids = [-1, mid, first]
            weights = np.linalg.solve(features[ids, :3].T, [0., 0., 1.])
            quadratic = features[ids, 3]/2  # Physical input t^2/2 has terminal slope one.
            bias = 1-weights@quadratic
            amp = abs(weights)@sensor[ids]
            assert bias > 0 and amp > 0
            stencils.append((len(TIMES)-mid, mid-first, ids, weights, bias, amp))
    clean_matrix, q = interval_design(ETA)
    assert len(results) == len(NOISES)*8 and set(results.N) == set(NOISES)
    for noise, data in results.groupby("N"):
        assert sorted(data.pattern) == list(range(1, 9))
        bounds = np.array([curvature*w[4]+noise*w[5] for w in stencils])
        equal_indices = [i for i,w in enumerate(stencils) if w[0] == w[1]]
        equal = stencils[min(equal_indices, key=bounds.__getitem__)]
        best = stencils[np.argmin(bounds)]
        for row in data.itertuples():
            assert (row.recent_steps, row.older_steps, row.equal_steps) == (best[0], best[1], equal[0])
            y = np.r_[0., clean_matrix@COEFF+noise*noise_pattern(row.pattern)]
            for stencil, saved, score in ((equal,row.equal_bound,row.equal_error),
                                         (best,row.optimized_bound,row.optimized_error)):
                _, _, ids, weights, bias, amp = stencil
                np.testing.assert_allclose(saved, curvature*bias+noise*amp, rtol=1e-11)
                stress = curvature*features[ids, 3]/2-noise*np.sign(weights)*sensor[ids]
                np.testing.assert_allclose(abs(weights@stress-curvature), saved, rtol=1e-11)
                np.testing.assert_allclose(abs(weights@y[ids]-q@COEFF), score, atol=3e-13)
    return len(stencils)



def check_signed_bounds(out):
    """Check the exported raw weights, integral of the signed kernel and each achieved error bound."""
    w = pd.read_csv(out/"calibrated_weights.csv", float_precision="round_trip")
    m = pd.read_csv(out/"mismatch_records.csv", float_precision="round_trip")
    weights = w.raw_weight.to_numpy()
    matrix, q = interval_design(ETA)
    np.testing.assert_allclose(w.time, TIMES, rtol=0, atol=1e-15)
    np.testing.assert_allclose(weights@matrix, q, atol=1e-12)
    cell_values = []
    for j, (left, right) in enumerate(zip(np.r_[0., TIMES[:-1]], TIMES)):
        cell_values.append(quad(lambda u: abs(np.exp(u-TIMES[j:])@weights[j:]), left, right,
                                epsabs=1e-14)[0])
    kernel = sum(cell_values)
    np.testing.assert_allclose(cell_values, w.cell_mass*abs(w.signed_cell_weight), atol=1e-13)
    np.testing.assert_allclose(m.kernel_gain, kernel, rtol=1e-12)
    np.testing.assert_allclose(m.fixed_gain, sum(abs(weights)), rtol=1e-12)
    for row in m.itertuples():
        data = matrix@COEFF+residual_response(row.rho,row.curvature)+row.N*noise_pattern(row.pattern)
        residual = data-matrix@np.array([row.c1, row.c2, row.c3])
        bias = 2*np.sqrt(row.curvature*row.rho)
        upper = abs(weights@residual)+row.N*sum(abs(weights))+row.rho*kernel+bias
        np.testing.assert_allclose(upper, row.signed_upper, atol=1e-13, rtol=0)
        assert row.terminal_error <= upper+1e-13 and upper <= row.upper+1e-13
    return kernel



if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    out = parser.parse_args().output
    check_count(out)
    print("E1: shared-sample construction and task ranks verified.")
    check_gains(out)
    print("E2: gains verified by independent primal problems on 80 spaces.")
    defect, separation, change = check_affine17(out)
    print("Theorem 4: rational sign and box-inclusion certificate independently verified.")
    print(f"17 raw readings: maximum discrepancy {defect:.6E}, slope gap {separation:.6E}, quadrature change {change:.3E}.")
    n_scores, m_scores = check_fits(out)
    print(f"E3/E4: verified {n_scores} scores and {m_scores} mismatch/control fits.")
    print(f"E3: verified {check_window_designs(out)} local stencils and window selections.")
    check_signed_bounds(out)
    print("E4: signed raw kernel and both realized-residual bounds verified.")

    from check_affine_recovery import check as check_affine_recovery
    check_affine_recovery(out)
