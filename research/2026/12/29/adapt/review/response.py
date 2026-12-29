"""Post-hoc: which policy distinguishes path-dependent dynamics from a static pad?"""
from pathlib import Path
import sys
D=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(D/'holdout'),str(D.parent/'2026-12-29-events/code')]
from common import *
from plant import trace
p=read(D/'results/predictions.json')
def phi(x,s):
    q=s['q'][:,:-1];v=s['v'][:,:-1]
    return np.stack([q,q*x[:,0,None],v,v*x[:,1,None],q**2,q*v,np.ones_like(q)],-1)*(q>0)[:,:,None]
def novelty(x,s,w):
    return s['f']-np.maximum(0,phi(x,s)@w)
for row,seed in zip(p['rows'],[k for seed in p['seeds']for k in np.random.SeedSequence(seed).spawn(2)]):
    x,pool,_=inputs(seed);x=np.vstack([x,pool[:24]])
    a=trace(row['task'],x,4800)
    for arm,r in row['log']['observations'].items():
        ids=np.array(r['ids']);ticks=np.array(r['times'])
        rest=np.setdiff1d(np.flatnonzero(np.arange(48)%4!=3),ids)
        # Fit on separate entire trajectories, withhold all selected rows.
        w=np.linalg.lstsq(phi(x,a)[rest].reshape(-1,7),a['f'][rest].ravel(),rcond=None)[0]
        b=trace(row['task'],x[ids],4800,np.column_stack([ticks,r['impulse']]))
        dr=novelty(x[ids],b,w)-novelty(x,a,w)[ids]
        df=b['f']-a['f'][ids]
        i=np.arange(12)[:,None];k=ticks[:,None]+1+np.arange(384)
        assert np.allclose(df[i,k][:,::12]/np.array(r['impulse'])[:,None]/1e4,np.array(r['response'])[:,:,2])
        assert (np.max(abs(df[i,k]),axis=1)>1.e-6).sum()==r['coverage']
        print(row['task'],arm,r['coverage'],round(np.mean(np.sqrt(np.mean(df[i,k]**2,1))),3),
              round(np.mean(np.sqrt(np.mean(dr[i,k]**2,1))),3))
