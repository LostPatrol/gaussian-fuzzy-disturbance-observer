"""Independent replay of E3(b) scores using cellwise quadrature and direct quotients.
Checks every exported candidate (not the nonconvex global optimum).
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
from channel import ROOT
from recovery import NOISES, FIT_PAD
from affine_recovery import (TRUE_C, TRUE_W, TRUE_BETA, CURVATURE, HOLDOUT_C,
                             HOLDOUT_W, HOLDOUT_BETA, HOLDOUT_NOISES)


def profile(t,c,w,beta):
    """Evaluate the normalized physical model from its three affine rules."""
    t=np.asarray(t); mu=np.exp(-.5*((t[...,None]-c)/w)**2)
    p=beta[:3]+(t[...,None]-.5)*beta[3:]
    return np.sum(mu*p,axis=-1)/np.sum(mu,axis=-1)


def independently_score(times,c,w,beta):
    """Integrate consecutive state increments and differentiate the terminal quotient."""
    nodes,weights=np.polynomial.legendre.leggauss(24)
    left=np.r_[0.,times[:-1]]; half=(times-left)/2
    x=times[:,None]-half[:,None]*(1-nodes)
    state=np.sum(half[:,None]*weights*np.exp(x-times[:,None])*profile(x,c,w,beta),axis=1)
    for i in range(1,len(times)):
        state[i]+=np.exp(left[i]-times[i])*state[i-1]
    mu=np.exp(-.5*((1-c)/w)**2); mup=mu*(c-1)/w**2
    p=beta[:3]+.5*beta[3:]; val=mu@p/mu.sum()
    task=(mup@(p-val)+mu@beta[3:])/mu.sum()
    return state,task


def stencils(times):
    """Enumerate the causal triples and their noise and curvature weights."""
    times=np.r_[0.,times]; n=len(times)-1
    f=np.array([[np.exp(-t),*[quad(lambda u:np.exp(u-t)*u**j,0,t,epsabs=1e-14)[0] for j in range(3)]] for t in times])
    for mid in range(1,n):
        for first in range(mid):
            ids=[n,mid,first]; weight=np.linalg.solve(f[ids,:3].T,[0.,0.,1.])
            bias=1-weight@f[ids,3]/2; gain=abs(weight)@(np.array(ids)!=0)
            yield n-mid,mid-first,ids,weight,bias,gain


def check_records(path,grids,noise_levels,centers,widths,coefficients):
    """Reconstruct every sampled response, target and comparator from exported parameters."""
    d=pd.read_csv(path,float_precision='round_trip'); maxgap=0.; passes={}; maxquot=0.
    assert len(d)==len(grids)*len(noise_levels)*8*3 and not d.duplicated(['n','N','pattern','method']).any()
    for n in grids:
        times=np.arange(1,n+1)/n; clean,truth=independently_score(times,centers,widths,coefficients); options=list(stencils(times)); passes[n]=0
        for N in noise_levels:
            best=min(options,key=lambda v:CURVATURE*v[4]+N*v[5])
            for k in range(1,9):
                y=clean+N*np.cos(2*np.pi*(k*17*times/19+k/11))
                g=d[(d.n==n)&(d.N==N)&(d.pattern==k)]; assert set(g.method)=={'calibrated','independent','local'}
                for row in g.itertuples():
                    if row.method=='local':
                        recent,older,ids,w,bias,gain=best; est=w@np.r_[0.,y][ids]
                        assert (row.recent_steps,row.older_steps)==(recent,older)
                        np.testing.assert_allclose(row.local_bound,CURVATURE*bias+N*gain,rtol=2e-11)
                        assert row.terminal_error<=row.local_bound+1e-12
                    else:
                        c=np.array([row.c1,row.c2,row.c3]);w=np.array([row.sigma1,row.sigma2,row.sigma3]);beta=np.array([row.b1,row.b2,row.b3,row.k1,row.k2,row.k3])
                        assert np.all((0<=c)&(c<=1)) and np.all((.2<=w)&(w<=.45)) and np.all(abs(beta)<=.1+1e-15)
                        z,est=independently_score(times,c,w,beta); r=max(abs(z-y)); maxgap=max(maxgap,abs(r-row.raw_residual)); maxquot=max(maxquot,r/N)
                        np.testing.assert_allclose(r,row.raw_residual,atol=2e-13,rtol=0)
                        np.testing.assert_allclose(r,row.residual_160,atol=2e-13,rtol=0)
                        assert int(r<=N+FIT_PAD)==row.residual_pass
                        if row.method=='independent': passes[n]+=row.residual_pass
                        else: assert row.residual_pass==1
                        t=np.linspace(0,1,1001); e=max(abs(profile(t,c,w,beta)-profile(t,centers,widths,coefficients)))
                        np.testing.assert_allclose(e,row.function_grid_error,atol=2e-13,rtol=0)
                    np.testing.assert_allclose([truth,est,abs(est-truth)],[row.truth,row.estimate,row.terminal_error],atol=3e-13,rtol=0)
    print(f'{path.name}: {len(d)} scores checked; unknown residual passes: {passes}; max raw residual discrepancy={maxgap:.3e}; max residual/noise={maxquot:.6f}')
    return passes,maxgap,maxquot


def check(out):
    """Verify the main and second-bank experiments against independent cell integrals."""
    check_records(out/'affine_noise_records.csv',(18,36),NOISES,TRUE_C,TRUE_W,TRUE_BETA)
    check_records(out/'affine_holdout_records.csv',(18,),HOLDOUT_NOISES,HOLDOUT_C,HOLDOUT_W,HOLDOUT_BETA)
    # Reconstruct each point of the plotted error curves and the other exported summary metrics.
    records = pd.read_csv(out/'affine_noise_records.csv', float_precision='round_trip')
    expected = records.groupby(['n','N','method']).agg(
        max_error=('terminal_error','max'), median_error=('terminal_error','median'),
        max_residual=('raw_residual','max'), pass_count=('residual_pass','sum'),
        median_seconds=('seconds','median'), max_quad_gap=('quadrature_gap','max'),
    ).reset_index()
    expected.loc[expected.method=='local','pass_count'] = np.nan
    saved = pd.read_csv(out/'affine_noise_summary.csv', float_precision='round_trip')
    pd.testing.assert_frame_equal(expected, saved, check_dtype=False, rtol=1e-12, atol=1e-20)
    print(f'E3(b): all {len(saved)} summary rows agree with the scored records.')
    # Independently tally the head-to-head results by matching the original pattern IDs.
    paired = pd.read_csv(out/'affine18_comparison.csv',float_precision='round_trip')
    assert len(paired)==16 and not paired.duplicated(['bank','N']).any()
    for bank,filename in [('first','affine_noise_records.csv'),('second','affine_holdout_records.csv')]:
        data = pd.read_csv(out/filename,float_precision='round_trip').set_index(['n','N','pattern','method']).sort_index()
        for level in NOISES:
            line = paired[(paired.bank==bank)&(paired.N==level)].iloc[0]
            values = data.loc[(18,level), 'terminal_error'].unstack('method').sort_index()
            assert list(values.index)==list(range(1,9))
            for method in ('calibrated','independent','local'):
                assert line[f'{method}_max']==max(values[method])
            signs = np.sign(values.local - values.independent)
            assert (line.independent_wins,line.local_wins,line.ties)==tuple((signs==v).sum() for v in (1,-1,0))
    print('E3(b): both 18-reading banks verified at all eight levels, including paired wins and ties.')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results');a=p.parse_args();check(a.output)
