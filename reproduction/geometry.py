"""Reproduce the sharp-count witness and study fixed and paired rule collisions."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from channel import (CAP, CENTERS, CHECK_ORDER, OPTIONS, ORDER, SHIFT, TIMES, WIDTH,
                     bank, design, gain_weights, optimum, quadrature, response)


FOUR = np.array([0.25, 0.50, 0.75, 1.0])  # Original ambiguous observation schedule.
ADDED = 0.875  # Additional raw observation that distinguishes the example.
SPACINGS = (0.25, 0.12, 0.06, 0.03, 0.01, 0.003, 0.001, 0.)  # Includes exact coincidence.
OTHER_C = np.array([0.16, 0.53, 0.86])  # Second model in the unknown-antecedent pair.
OTHER_W = np.array([0.24, 0.33, 0.40])  # Unequal second-bank widths.
CENTER_CHANGE = np.array([0.035, -0.015, 0.025])  # Second-bank center perturbation.
WIDTH_CHANGE = np.array([0.045, 0.025, -0.035])  # Independently chosen width perturbation.
BOX_TEST = 1e-5  # Raw noise amplitude used to test the recovery weights.


def count_study(out):
    """Find two bounded coefficient vectors with the same four raw observations."""
    plus, qp = design(FOUR, CENTERS + SHIFT)
    minus, qm = design(FOUR, CENTERS - SHIFT)
    equality = np.column_stack((plus, -minus))
    # The small interior slack permits the same equality projection used in v5.
    x = optimum(linprog(np.r_[-qp, qm], A_eq=equality, b_eq=np.zeros(len(FOUR)),
                        bounds=(-CAP+2e-11, CAP-2e-11), options=OPTIONS))
    x -= np.linalg.pinv(equality) @ (equality @ x)
    cp, cm = np.split(x, 2)
    ts = np.unique(np.r_[np.linspace(0, 1, 401), FOUR, ADDED])
    mp, _ = design(ts, CENTERS + SHIFT, order=CHECK_ORDER)
    mm, _ = design(ts, CENTERS - SHIFT, order=CHECK_ORDER)
    fp, dp = bank(ts, CENTERS + SHIFT)
    fm, dm = bank(ts, CENTERS - SHIFT)
    delta_z = mp @ cp - mm @ cm
    residual = np.max(np.abs(delta_z[np.isin(ts, FOUR)]))
    gap = qp @ cp - qm @ cm
    added_gap = float(delta_z[ts == ADDED].item())
    assert np.max(np.abs(x)) <= CAP and residual < 2e-13 and abs(added_gap) > 1e-8 and gap > 0.0028
    rows = []
    for eta, c, q in ((SHIFT, cp, qp), (-SHIFT, cm, qm)):
        rows.append(dict(shift=eta, c1=c[0], c2=c[1], c3=c[2], derivative=q@c,
                         raw_four_gap=residual, derivative_gap=gap, fifth_state_gap=added_gap))
    pd.DataFrame(rows).to_csv(out/"count_pair.csv", index=False)
    pd.DataFrame(dict(t=ts, state_gap=delta_z, signal_gap=fp@cp-fm@cm,
                      slope_gap=dp@cp-dm@cm)).to_csv(out/"count_profiles.csv", index=False)
    ranks = []
    for label, times in (("calibrated3", FOUR[[0, 1, 3]]), ("pair4", FOUR),
                         ("pair5", np.sort(np.r_[FOUR, ADDED]))):
        mat, task = design(times, CENTERS+SHIFT, order=CHECK_ORDER)
        if label.startswith("pair"):
            other, qother = design(times, CENTERS-SHIFT, order=CHECK_ORDER)
            # Both models contain the constant, so only two extra columns are needed.
            mat = np.column_stack((mat, other[:, [0, 2]]))
            task = np.r_[task, qother[[0, 2]]]
        ranks.append(dict(design=label, rank=np.linalg.matrix_rank(mat),
                          augmented_rank=np.linalg.matrix_rank(np.vstack((mat, task)))))
    pd.DataFrame(ranks).to_csv(out/"count_designs.csv", index=False)


def collision_basis(t, spacing):
    """Evaluate well-scaled exact coordinates of the symmetric bank, including its rank loss."""
    t = np.asarray(t)
    ones = np.ones_like(t)[..., None]
    if spacing == 0:
        return ones, 0*ones
    d = spacing
    beta = np.exp(-0.5 * (d/WIDTH)**2)
    x = d*(t-0.5)/WIDTH**2
    dx = d/WIDTH**2
    denom = 1 + 2*beta*np.cosh(x)
    ddenom = 2*beta*np.sinh(x)*dx
    # sinh(x/2)^2 avoids subtracting nearly equal memberships in the even direction.
    odd = 2*beta*np.sinh(x)/d
    even = 4*beta*np.sinh(x/2)**2/d**2
    numer = np.stack((odd, even), axis=-1)
    deriv = np.stack((2*beta*np.cosh(x)*dx/d, 2*beta*np.sinh(x)*dx/d**2), axis=-1)
    values = numer/denom[..., None]
    slopes = (deriv-values*ddenom[..., None])/denom[..., None]
    return np.concatenate((ones, values), axis=-1), np.concatenate((0*ones, slopes), axis=-1)


def pair_basis(t, spacing, centers, widths):
    """Extend the collision basis by two features of the unequal-width bank; both contain one."""
    p, dp = collision_basis(t, spacing)
    m, dm = bank(t, centers, widths)
    return np.concatenate((p, m[..., [0, 2]]), axis=-1), np.concatenate((dp, dm[..., [0, 2]]), axis=-1)



def collision_study(out):
    """Evaluate gains twice in stable coordinates and verify on the original rule columns."""
    rows = []
    paired_rows = []
    n = BOX_TEST*np.cos(2*np.pi*(np.arange(1, len(TIMES)+1)/19+1/11))
    coeff = np.array([0.065, -0.045, 0.09])  # Common bounded test profile coefficients.
    for d in SPACINGS:
        centers = 0.5 + d*np.array([-1., 0., 1.])
        raw, q = design(TIMES, centers, order=CHECK_ORDER)
        cond = np.linalg.cond(raw/np.linalg.norm(raw, axis=0)) if d else np.inf
        choices = [(None, None)] + [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        for i, j in choices:
            if i is None:
                label = "fixed"
                basis = partial(collision_basis, spacing=d)
            else:
                label = "pair"
                oc, ow = OTHER_C+i*CENTER_CHANGE, OTHER_W+j*WIDTH_CHANGE
                other, qo = design(TIMES, oc, ow, CHECK_ORDER)
                basis = partial(pair_basis, spacing=d, centers=oc, widths=ow)
            matrix = response(TIMES, lambda t: basis(t)[0])
            task = basis(1.)[1]
            weights = gain_weights(matrix, task)
            checked = response(TIMES, lambda t: basis(t)[0], CHECK_ORDER)
            second = gain_weights(checked, task)
            raw_defect = np.max(np.abs(raw.T @ weights-q))
            if label == "pair":
                raw_defect = max(raw_defect, np.max(np.abs(other.T @ weights-qo)))
            gain = np.linalg.norm(weights, 1)
            assert raw_defect < 2e-9 and abs(gain-np.linalg.norm(second, 1)) < 3e-6
            error = abs(weights @ (raw @ coeff+n) - q @ coeff)
            assert error <= BOX_TEST*gain+1e-9
            row = dict(spacing=d, space=label, rank=np.linalg.matrix_rank(checked),
                       column_condition=cond, gain=gain, terminal_error=error,
                       raw_exactness=raw_defect, gain_order_change=abs(gain-np.linalg.norm(second,1)))
            if i is None or (i, j) == (0, 0):
                rows.append(row)
            if label == "pair":
                paired_rows.append(dict(row, center_index=i, width_index=j))
    pd.DataFrame(rows).to_csv(out/"collisions.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out/"collision_pairs.csv", index=False)
