"""Verify the fixed-point signs and independently integrate the high-precision 17-reading pair."""

import csv
from decimal import Decimal as D, localcontext
from math import cos, pi
from fractions import Fraction as Q
from itertools import product


def certified_corners():
    """Check the full matrix-entry boxes at their vertices using exact rational arithmetic."""
    def ranges(lo,hi):
        """Use endpoint differences of the actual ordered sum nodes to bound each reciprocal product."""
        nodes = [[a+b for a in (0,1,v) for b in (0,2,5)] for v in (lo,hi)]
        boxes = []
        for j in range(9):
            sign = 1
            small = large = Q(1)
            for k in range(9):
                if k == j:
                    continue
                x,y = [p[j]-p[k] for p in nodes]
                assert x*y > 0
                sign *= 1 if x>0 else -1
                small *= min(abs(x),abs(y))
                large *= max(abs(x),abs(y))
            boxes.append((sign*Q(99928,100000)/large,sign/small))
        return boxes

    def det(c):
        """Evaluate the determinant by the six permutation products."""
        a,b,d,e,f,g,h,i,j = c
        return a*f*j+b*g*h+d*e*i-d*f*h-b*e*j-a*g*i

    low,high = Q(399,100),Q(3991,1000)
    assert max(map(det,product(*ranges(low,low)))) < 0
    assert min(map(det,product(*ranges(high,high)))) > 0
    for k in range(20):
        lo,hi = (low+j*(high-low)/20 for j in (k,k+1))
        for c in product(*ranges(lo,hi)):
            minor = c[0]*c[4]-c[3]*c[1]
            pivot = c[1]-15*c[0]
            assert minor>0 and pivot>0
            # Each tested polynomial is affine in every individual entry.
            assert 4*pivot < c[4]-15*c[3] < 5*pivot
            assert 40*pivot < c[7]-15*c[6] < 63*pivot
            num = c[2]*c[4]-c[5]*c[1]+15*(c[0]*c[5]-c[3]*c[2])
            assert 100*minor < num < 150*minor


def gauss_rule(n):
    """Compute high-precision Legendre quadrature by Newton iteration, independently of radial moments."""
    rule = []
    for i in range(1,n//2+1):
        x = D(str(cos(pi*(i-.25)/(n+.5))))
        for _ in range(18):
            p0,p1 = D(1),x
            for j in range(2,n+1):
                p0,p1 = p1,((2*j-1)*x*p1-(j-1)*p0)/j
            grad = n*(p0-x*p1)/(1-x*x)
            change = p1/grad
            x -= change
            if abs(change) < D("1e-116"):
                break
        else:
            raise ArithmeticError("Legendre node failed to converge.")
        weight = 2/((1-x*x)*grad*grad)
        rule += [(-x,weight),(x,weight)]
    return rule


def physical_value(t,bank):
    """Evaluate the original peak-one Gaussian quotient and its time derivative."""
    terms = [(-(t-center)**2/(2*width**2)).exp() for center,width,_,_ in bank]
    den = sum(terms)
    p = [a+b*t for _,_,a,b in bank]
    value = sum(w*z for w,z in zip(terms,p))/den
    slope = sum(w*(b+(center-t)*(z-value)/width**2)
                for w,z,(center,width,a,b) in zip(terms,p,bank))/den
    return value,slope


def check_affine17(out):
    """Audit the certificate at rational vertices and the model pair on all 17 original raw prefixes."""
    certified_corners()
    with localcontext() as ctx:
        ctx.prec = 125
        banks = {"plus":[],"minus":[]}
        with (out/"affine17_models.csv").open(encoding="utf-8") as data:
            for row in csv.DictReader(data):
                banks[row["bank"]].append(tuple(D(row[key]) for key in ("center","width","intercept","slope")))
        plus,minus = banks["plus"],banks["minus"]
        for bank in (plus,minus):
            assert len({z[0] for z in bank}) == len({z[1] for z in bank}) == 3
        slope_gap = abs(physical_value(D(1),plus)[1]-physical_value(D(1),minus)[1])
        levels = []
        for n in (24,32):
            rule = gauss_rule(n)
            states = []
            for j in range(1,18):
                half = D(j)/34
                for bank in (plus,minus):
                    states.append(half*sum(w*physical_value(half*(1+x),bank)[0] for x,w in rule))
            levels.append(states)
        defect = max(abs(x-y) for x,y in zip(levels[-1][::2],levels[-1][1::2]))
        change = max(abs(x-y) for x,y in zip(*levels))
        assert slope_gap > D("1e-55") and defect < D("1e-80") and change < D("1e-95")
        return defect,slope_gap,change


if __name__ == "__main__":
    certified_corners()
    print("Verified the rational sign and box-inclusion certificate.")
