"""E3(b): unknown independent Gaussian antecedents, affine consequents.
Record-independent starts, bounded joint LS proposals, then minimax consequent LP.
No warm starts across records, no use of generating antecedents in unknown fit.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, linprog
from scipy.special import softmax
from channel import CAP, CHECK_ORDER, ORDER, OPTIONS, ROOT, quadrature, bank, response, optimum
from recovery import NOISES, FIT_PAD, SCORE_T
from windows import available_windows

# First bank: centers, widths, and coefficients of p_j(t) = b_j + k_j(t - 0.5).
TRUE_C=np.array([.18,.52,.82]); TRUE_W=np.array([.24,.33,.40])
TRUE_B=np.array([.065,-.045,.09]); TRUE_K=np.array([.04,-.06,.03]); TRUE_BETA=np.r_[TRUE_B,TRUE_K]
# A second generating bank for an 18-reading check with the original solver and starts.
HOLDOUT_C = np.array([.30, .38, .74])
HOLDOUT_W = np.array([.36, .22, .28])
HOLDOUT_BETA = np.array([-.055, .075, -.025, -.04, .065, -.075])
HOLDOUT_NOISES = NOISES  # Compare the two banks at identical noise levels and pattern indices.
# Elementwise constraints on the three centers, three widths, and six consequent coefficients.
LOW=np.r_[np.zeros(3),np.full(3,.20),np.full(6,-CAP)]
HIGH=np.r_[np.ones(3),np.full(3,.45),np.full(6,CAP)]
# Uniform score and score-derivative ranges give a curvature cap for the local comparator.
D=1/.20**2; D2=1/.20**2-1/.45**2
CURVATURE=1.5*CAP*(D**2/2+D2/2)+CAP*D
# Budgets for starts, least-squares proposals, and noise-box feasibility refinement.
MAX_STARTS=6; MAX_NFEV=350; MAX_FEAS_NFEV=6000


def features(t,c,w):
    """Return the six physical basis functions for centered affine consequents."""
    phi,_=bank(t,c,w)
    return np.concatenate((phi,(np.asarray(t)[...,None]-.5)*phi),axis=-1)


def affine_design(times,c,w,order=ORDER):
    """Construct the raw observation columns and their terminal derivative weights."""
    phi,prime=bank(1.,c,w)
    return response(times,lambda t:features(t,c,w),order),np.r_[prime,phi+.5*prime]


def affine_lp(S,y):
    """Minimize the maximum absolute raw residual under the consequent bounds."""
    p=S.shape[1]; base=np.clip(np.linalg.lstsq(S,y,rcond=None)[0],-CAP,CAP)
    rhs=y-S@base; scale=max(np.max(abs(rhs)),1e-10)
    A=np.column_stack((np.vstack((S,-S)),-np.ones(2*len(y))))
    bounds=list(zip((-CAP-base)/scale,(CAP-base)/scale))+[(0.,None)]
    x=optimum(linprog(np.r_[np.zeros(p),1.],A_ub=A,b_ub=np.r_[rhs,-rhs]/scale,bounds=bounds,options=OPTIONS,method='highs'))
    beta=np.clip(base+scale*x[:-1],-CAP,CAP)
    return np.max(abs(S@beta-y)),beta


class JointModel:
    """Cached quadrature, analytic parameter Jacobian."""
    def __init__(self,times,y):
        """Cache the state-channel quadrature for this measured record."""
        nodes,weights=quadrature(ORDER); self.t=times[:,None]*(nodes+1)/2
        self.w=times[:,None]/2*weights*np.exp(self.t-times[:,None]); self.y=y; self.last=None
    def evaluate(self,x):
        """Compute the scaled residual and its Jacobian in the twelve physical parameters."""
        if self.last is not None and np.array_equal(self.last,x): return self.res,self.jac
        c,w,b,k=np.split(x,4); delta=self.t[...,None]-c; h=self.t[...,None]-.5
        phi=softmax(-.5*(delta/w)**2,axis=-1); p=b+h*k
        f=np.sum(phi*p,axis=-1); diff=phi*(p-f[...,None])
        vals=np.concatenate((diff*delta/w**2,diff*delta**2/w**3,phi,h*phi),axis=-1)
        self.res=(np.einsum('ij,ij->i',self.w,f)-self.y)*1e4
        self.jac=np.einsum('ij,ijk->ik',self.w,vals)*1e4; self.last=x.copy()
        return self.res,self.jac


def starts(times,y):
    """Initialize consequents from the record for each prescribed antecedent vector."""
    rng=np.random.default_rng(20261203)
    candidates=[(np.array([.15,.50,.85]),np.full(3,.30)),(np.array([.1,.5,.9]),np.array([.40,.25,.35]))]
    candidates += [(np.sort(rng.uniform(.02,.98,3)),rng.uniform(.21,.44,3)) for _ in range(MAX_STARTS-2)]
    for c,w in candidates:
        r,beta=affine_lp(affine_design(times,c,w)[0],y)
        yield r,np.r_[c,w,beta]


def unknown_fit(times,y,N):
    """Return the best raw-residual candidate reached under the fixed search budget."""
    model=JointModel(times,y); best=None; evaluations=0; proposals=[]
    for count,(r,x0) in enumerate(starts(times,y),1):
        if best is None or r<best[0]: best=(r,x0)
        if best[0]<=N+FIT_PAD: break
        sol=least_squares(lambda x:model.evaluate(x)[0],x0,jac=lambda x:model.evaluate(x)[1],bounds=(LOW,HIGH),x_scale='jac',ftol=1e-10,xtol=1e-10,gtol=1e-9,max_nfev=MAX_NFEV)
        evaluations+=sol.nfev
        r,beta=affine_lp(affine_design(times,sol.x[:3],sol.x[3:6])[0],y)
        proposal=(r,np.r_[sol.x[:6],beta]); proposals.append(proposal)
        if r<best[0]: best=proposal
        if best[0]<=N+FIT_PAD: break
    # If the LS+LP proposals miss the noise box, minimize only box violations.
    # The target has a small inward numerical margin relative to the check.
    target=(N+FIT_PAD*.3)*1e4
    def fun(x):
        """Keep the signed residual excess outside the proposed noise box."""
        r,j=model.evaluate(x); return np.sign(r)*np.maximum(abs(r)-target,0.)
    def jac(x):
        """Use the joint Jacobian on rows whose residual exceeds the target."""
        r,j=model.evaluate(x); return j*(abs(r)>target)[:,None]
    polish_evals=0
    if best[0]>N+FIT_PAD:
        for _,x0 in sorted([best,*proposals],key=lambda a:a[0]):
            sol=least_squares(fun,x0,jac=jac,bounds=(LOW,HIGH),x_scale=HIGH-LOW,ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=MAX_FEAS_NFEV)
            polish_evals+=sol.nfev
            r,beta=affine_lp(affine_design(times,sol.x[:3],sol.x[3:6])[0],y)
            if r<best[0]: best=(r,np.r_[sol.x[:6],beta])
            if best[0]<=N+FIT_PAD: break
    return best[1],count,evaluations,polish_evals


def evaluate_case(case, centers=TRUE_C, widths=TRUE_W, coefficients=TRUE_BETA):
    """Generate and score one record; only the calibrated comparator receives the true gates."""
    n,N,k=case; times=np.arange(1,n+1)/n
    S,q=affine_design(times,centers,widths,CHECK_ORDER); clean=S@coefficients; truth=q@coefficients
    # Common continuous noise pattern on nested grids; agrees with E3(a) at n=17.
    y=clean+N*np.cos(2*np.pi*(k*17*times/19+k/11))
    signal=features(SCORE_T,centers,widths)@coefficients; rows=[]
    for method in ('calibrated','independent'):
        start=perf_counter()
        if method=='calibrated':
            _,beta=affine_lp(affine_design(times,centers,widths)[0],y)
            x=np.r_[centers,widths,beta]; attempts=0; nfev=0; polish_evals=0
        else: x,attempts,nfev,polish_evals=unknown_fit(times,y,N)
        seconds=perf_counter()-start
        c,w,b,kk=np.split(x,4); idx=np.argsort(c); c,w,b,kk=[v[idx] for v in (c,w,b,kk)]; beta=np.r_[b,kk]
        Scheck,qcheck=affine_design(times,c,w,CHECK_ORDER); Shigh,_=affine_design(times,c,w,160)
        r=np.max(abs(Scheck@beta-y)); rhi=np.max(abs(Shigh@beta-y)); est=qcheck@beta
        rows.append(dict(n=n,N=N,pattern=k,method=method,truth=truth,estimate=est,terminal_error=abs(est-truth),function_grid_error=np.max(abs(features(SCORE_T,c,w)@beta-signal)),raw_residual=r,residual_pass=int(r<=N+FIT_PAD),quadrature_gap=np.max(abs((Scheck-Shigh)@beta)),residual_160=rhi,seconds=seconds,starts=attempts,nfev=nfev,polish_nfev=polish_evals,**{f'{name}{j+1}':v[j] for name,v in [('c',c),('sigma',w),('b',b),('k',kk)] for j in range(3)}))
    windows=available_windows(np.r_[0.,times],1.,np.r_[0.,np.ones(n)])
    best=min(windows,key=lambda w:w.bound(N,CURVATURE)); est=best.estimate(np.r_[0.,y])
    rows.append(dict(n=n,N=N,pattern=k,method='local',truth=truth,estimate=est,terminal_error=abs(est-truth),local_bound=best.bound(N,CURVATURE),recent_steps=n-best.middle,older_steps=best.middle-best.first))
    return rows


def heldout_case(case):
    """Use the fixed second profile with the same record-only unknown fit."""
    return evaluate_case(case, HOLDOUT_C, HOLDOUT_W, HOLDOUT_BETA)


def compare_banks(out):
    """Export 18-reading maxima and matched-pattern wins for every bank and noise level."""
    rows = []
    files = (('first','affine_noise_records.csv'), ('second','affine_holdout_records.csv'))
    for bank, filename in files:
        records = pd.read_csv(out / filename, float_precision='round_trip')
        for level, group in records[records.n == 18].groupby('N'):
            errors = group.pivot(index='pattern', columns='method', values='terminal_error')
            if list(errors.index) != list(range(1,9)) or errors.isna().any().any():
                raise ValueError(f'Incomplete pattern group for {bank} at {level}.')
            rows.append(dict(bank=bank, N=level, **{f'{m}_max': errors[m].max() for m in errors},
                             independent_wins=(errors.independent < errors.local).sum(),
                             local_wins=(errors.local < errors.independent).sum(),
                             ties=(errors.local == errors.independent).sum()))
    pd.DataFrame(rows).to_csv(out / 'affine18_comparison.csv', index=False)


def run(out,workers=1):
    """Score every main and held-out record and retain all returned candidates."""
    out.mkdir(parents=True,exist_ok=True); cases=[(n,N,k) for n in (18,36) for N in NOISES for k in range(1,9)]; rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,rr in enumerate(pool.map(evaluate_case,cases),1):
            rows.extend(rr)
            if j%8==0:
                print(f'{j}/{len(cases)} cases; unknown passes {sum(r["residual_pass"] for r in rows if r["method"]=="independent")}/{j}',flush=True)
                pd.DataFrame(rows).to_csv(out/'affine_noise_partial.csv',index=False)
        holdout = [(18, level, k) for level in HOLDOUT_NOISES for k in range(1, 9)]
        heldout = [row for group in pool.map(heldout_case, holdout) for row in group]
        pd.DataFrame(heldout).to_csv(out/'affine_holdout_records.csv',index=False)
    df=pd.DataFrame(rows); df.to_csv(out/'affine_noise_records.csv',index=False)
    summary=df.groupby(['n','N','method']).agg(max_error=('terminal_error','max'),median_error=('terminal_error','median'),max_residual=('raw_residual','max'),pass_count=('residual_pass','sum'),median_seconds=('seconds','median'),max_quad_gap=('quadrature_gap','max')).reset_index()
    summary.loc[summary.method=='local','pass_count']=np.nan; summary.to_csv(out/'affine_noise_summary.csv',index=False)
    compare_banks(out)
    (out/'affine_noise_partial.csv').unlink(missing_ok=True)
    return df


if __name__=='__main__':
    p=ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,default=ROOT/'results'); p.add_argument('--workers',type=int,default=1)
    a=p.parse_args(); run(a.output,a.workers)
