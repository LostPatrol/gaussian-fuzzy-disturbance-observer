"""Compute a high-precision representative of the certified 17-reading ambiguity on the uniform integrator."""

from decimal import Decimal as D, localcontext
from math import factorial

import pandas as pd


PRECISION = 150  # Decimal digits; the signed endpoint difference is far below binary64 precision.
EPSILON = D("0.00001")  # Same finite radial scale as the exact rational certificate.
ORDER = 32  # Degree of the analytic radial integrands used on these short exponential scales.
TOL = D("1e-78")  # Tolerance on gate masses and on the free exponent.
Z = D(15)  # Second gate mass used to recover the row and column factors.


def solve(matrix, rhs):
    """Solve a small Decimal system by elimination with columnwise maximum pivots."""
    a = [list(row)+[value] for row,value in zip(matrix,rhs)]
    n = len(a)
    for j in range(n):
        pivot = max(range(j,n),key=lambda i:abs(a[i][j]))
        a[j],a[pivot] = a[pivot],a[j]
        assert a[j][j]
        for i in range(j+1,n):
            ratio = a[i][j]/a[j][j]
            for k in range(j+1,n+1):
                a[i][k] -= ratio*a[j][k]
    x = [D(0)]*n
    for i in reversed(range(n)):
        x[i] = (a[i][-1]-sum(a[i][j]*x[j] for j in range(i+1,n)))/a[i][i]
    return x


def factors(c):
    """Recover both gate-mass vectors and the column relation from a flattened 3-by-3 matrix."""
    A,B = solve([[c[0],c[1]],[c[3],c[4]]],[c[2],c[5]])
    row = [c[3*i+1]-Z*c[3*i] for i in range(3)]
    r = [v/row[0] for v in row]
    s = [D(1),Z,A+Z*B]
    defect = c[8]-A*c[6]-B*c[7]  # Vanishes exactly at rank two.
    return r,s,B,row[0],defect


def moment_pair(theta):
    """Solve the eight radial moment equations at fixed theta and update their positive denominator."""
    alpha,beta = [D(0),D(1),theta],[D(0),D(2),D(5)]
    nodes = [a+b for a in alpha for b in beta]
    vandermonde = [[D(1)]*9]+[[v**j for v in nodes] for j in range(1,9)]
    c = solve(vandermonde,[D(0)]*8+[D(1)])
    r,s,*_ = factors(c)
    ends = [(D(2*i+1)/17)**2 for i in range(9)]
    primitives = [[(right**(j+1)-left**(j+1))/(j+1) for j in range(ORDER+1)]
                  for left,right in zip(ends,ends[1:])]
    exp_series = [[D(1)]+[(-EPSILON*v)**j/D(factorial(j)) for j in range(1,ORDER+1)] for v in nodes]
    for _ in range(24):
        masses = [x*y for x in r for y in s]
        den = [sum(w*ex[j] for w,ex in zip(masses,exp_series)) for j in range(ORDER+1)]
        columns = []
        for ex in exp_series:
            ratio = []
            for j in range(ORDER+1):
                ratio.append((ex[j]-sum(den[k]*ratio[j-k] for k in range(1,j+1)))/den[0])
            columns.append([sum(u*v for u,v in zip(row,ratio)) for row in primitives])
        c = solve([*zip(*columns),vandermonde[8]],[D(0)]*8+[D(1)])
        nr,ns,B,pivot,defect = factors(c)
        if max(abs(x-y) for x,y in zip(r+s,nr+ns)) < TOL:
            return alpha,beta,c,nr,ns,B,pivot,defect
        r,s = nr,ns
    raise ArithmeticError("Gate masses failed to converge.")


def example_study(out):
    """Build unit-peak Gaussians in physical time and export enough digits for independent integration."""
    with localcontext() as ctx:
        ctx.prec = PRECISION
        left,right = D("3.990"),D("3.991")
        fleft,fright = moment_pair(left)[-1],moment_pair(right)[-1]
        assert fleft*fright < 0
        for _ in range(20):
            current = right-fright*(right-left)/(fright-fleft)
            assert D("3.990") < current < D("3.991")
            result = moment_pair(current)
            if abs(current-right) < TOL:
                break
            left,right,fleft,fright = right,current,fright,result[-1]
        else:
            raise ArithmeticError("The rank-two root failed to converge.")
        alpha,beta,c,r,s,B,pivot,defect = result
        plus = [c[3*i]/r[i] for i in range(3)]
        minus = [D(0),-pivot/Z,-B*pivot/s[2]]
        rows = []
        for tag,exponents,masses,consequent in (("plus",alpha,r,plus),("minus",beta,s,minus)):
            d0,d1 = [(masses[i+1]/masses[i]).ln()/(exponents[i+1]-exponents[i]) for i in (0,1)]
            assert d0>d1>0
            base = exponents[2]*d1/(d0-d1)
            h = d0*base*(base+exponents[1])
            for i,(rate,weight,coefficient) in enumerate(zip(exponents,masses,consequent)):
                precision = base+rate
                # x=2t-1; these are the centers, widths and affine coefficients in the actual time t.
                center = (1+(h/EPSILON).sqrt()/precision)/2
                width = 1/(2*(2*EPSILON*precision).sqrt())
                rows.append(dict(bank=tag,rule=i,center=str(center),width=str(width),
                                 intercept=str(-coefficient),slope=str(2*coefficient),
                                 rate=str(rate),mass=str(weight)))
        pd.DataFrame(rows).to_csv(out/"affine17_models.csv",index=False)
