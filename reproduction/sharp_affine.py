"""Exact rational enclosures for the two three-rule Gaussian banks in the 17-sample ambiguity proof."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from math import prod

import pandas as pd


@dataclass(frozen=True)
class Interval:
    """Closed interval with exact rational endpoints; operations enclose every real input."""

    lo: Q
    hi: Q

    def __add__(self, other):
        """Enclose the sum of two intervals."""
        other = box(other)
        return Interval(self.lo+other.lo,self.hi+other.hi)

    __radd__ = __add__

    def __neg__(self):
        """Reverse signs and endpoints."""
        return Interval(-self.hi,-self.lo)

    def __sub__(self, other):
        """Enclose the difference."""
        return self+(-box(other))

    def __rsub__(self, other):
        """Subtract from a scalar or another interval."""
        return box(other)+(-self)

    def __mul__(self, other):
        """Enclose all four products of the interval endpoints."""
        other = box(other)
        corners = [a*b for a,b in product((self.lo,self.hi),(other.lo,other.hi))]
        return Interval(min(corners),max(corners))

    __rmul__ = __mul__

    def __truediv__(self, other):
        """Enclose a quotient when the denominator is bounded away from zero."""
        other = box(other)
        assert other.lo*other.hi > 0
        return self*Interval(1/other.hi,1/other.lo)

    def __rtruediv__(self, other):
        """Divide a scalar by this nonzero interval."""
        return box(other)/self


def box(value):
    """Promote an integer or a fraction to its exact singleton."""
    return value if isinstance(value,Interval) else Interval(Q(value),Q(value))


LEFT = Q(399,100)  # Lower value of the free exponent in the third rule.
RIGHT = Q(3991,1000)  # Upper value gives the opposite determinant sign.
EPS = Q(1,100_000)  # Concrete positive separation of the radial exponential frequencies.
MASS = 15  # Second raw gate weight in the second bank.
COFACTOR = Interval(1-72*EPS,Q(1))  # Uniform enclosure of order-eight exponential alternants.


def coefficient_box(theta):
    """Enclose the signed integral cofactors, up to their common positive normalization."""
    # A node c+d*theta is represented symbolically so shared theta cancels in differences.
    nodes = [(a+b,d) for a,d in ((0,0),(1,0),(0,1)) for b in (0,2,5)]
    values = []
    for j,(c,d) in enumerate(nodes):
        differences = [(c-h)+(d-k)*theta for i,(h,k) in enumerate(nodes) if i != j]
        values.append(COFACTOR/prod(differences))
    return [values[0:3],values[3:6],values[6:9]]


def quantities(theta):
    """Enclose the determinant, the column-basis minor and the recovered positive gate masses."""
    c = coefficient_box(theta)
    det = sum(c[0][j]*(c[1][(j+1)%3]*c[2][(j+2)%3]-c[1][(j+2)%3]*c[2][(j+1)%3])
              for j in range(3))
    minor = c[0][0]*c[1][1]-c[1][0]*c[0][1]
    # Solve c2=A*c0+B*c1 on its first two rows, and define R from c1-15*c0.
    A = (c[0][2]*c[1][1]-c[1][2]*c[0][1])/minor
    B = (c[0][0]*c[1][2]-c[1][0]*c[0][2])/minor
    row = [line[1]-MASS*line[0] for line in c]
    return dict(determinant=det,minor=minor,pivot=row[0],R1=row[1]/row[0],
                R2=row[2]/row[0],S2=A+MASS*B)


def sharp_study(out):
    """Recompute the exact signs and the uniform factorization bounds used in Theorem 4."""
    left = quantities(box(LEFT))["determinant"]
    right = quantities(box(RIGHT))["determinant"]
    assert left.hi < 0 < right.lo
    # Subdivision only sharpens interval dependency in the rational expressions.
    parts = 20
    cells = [quantities(Interval(LEFT+i*(RIGHT-LEFT)/parts,LEFT+(i+1)*(RIGHT-LEFT)/parts))
             for i in range(parts)]
    bounds = {"det_left":left,"det_right":right}
    for key in ("minor","pivot","R1","R2","S2"):
        bounds[key] = Interval(min(c[key].lo for c in cells),max(c[key].hi for c in cells))
    assert bounds["minor"].lo > 0 and bounds["pivot"].lo > 0
    for key,low,high in (("R1",4,5),("R2",40,63),("S2",100,150)):
        assert low < bounds[key].lo <= bounds[key].hi < high
    # Record only the exact sign and containment conditions needed for Brouwer's theorem.
    conditions = [
        ("determinant at left endpoint is negative", left.hi < 0),
        ("determinant at right endpoint is positive", right.lo > 0),
        ("minor and pivot are positive throughout the box", bounds["minor"].lo > 0 and bounds["pivot"].lo > 0),
        ("R1 image lies in (4,5)", Q(4) < bounds["R1"].lo and bounds["R1"].hi < Q(5)),
        ("R2 image lies in (40,63)", Q(40) < bounds["R2"].lo and bounds["R2"].hi < Q(63)),
        ("S2 image lies in (100,150)", Q(100) < bounds["S2"].lo and bounds["S2"].hi < Q(150)),
    ]
    assert all(ok for _,ok in conditions)
    pd.DataFrame([dict(condition=condition, verified=ok) for condition,ok in conditions]).to_csv(out/"affine17_certificate.csv",index=False)
