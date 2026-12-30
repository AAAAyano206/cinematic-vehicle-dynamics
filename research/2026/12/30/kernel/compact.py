"""Simplest non-growing baseline with its own chain of deployed parents."""
import numpy as np
from splitfit import _fit_contact,_digest,_scores,_rollout,_refine_profile,_exceeded,UNITS,HZ

def propose(parent,x,reference,budget=6):
    assert len(parent['terms'])==1 and budget==6
    def evaluate(m):
        a=_rollout(m,x)
        e=_scores(a,reference)
        assert np.isfinite(e).all()
        return e,float((e/UNITS).mean()),_exceeded(a)
    e0,initial,bad=evaluate(parent)
    assert not bad
    best=parent
    minimum=initial
    logs=[]
    contact=_fit_contact(parent,x,reference)
    for phase in range(budget-1):
        q=reference['q'][:,phase:-1:8]
        v=reference['v'][:,phase:-1:8]
        y=(np.diff(reference['v'],axis=1)*HZ-parent['beta']*reference['f'])[:,phase::8]
        a,b,c=parent['weights']
        center,width=parent['terms'][0]
        rms=np.sqrt(np.mean((y-a-b*v-c*np.tanh((q-center)/width))**2,axis=1))
        floor=max(1e-6,float(np.quantile(rms,.25)))
        w=np.repeat(floor/np.maximum(rms,floor),q.shape[1])
        terms,coeff,_=_refine_profile(q.ravel(),v.ravel(),y.ravel()*w,w,np.array(parent['terms']))
        m=dict(parent,terms=terms.tolist(),weights=coeff.tolist(),force=contact)
        err,cost,bad=evaluate(m)
        harms=np.flatnonzero((err>e0).any(1)).tolist()
        if not bad and not harms and cost<minimum:
            best,minimum=m,cost
        logs.append(dict(model=m,phase=phase,cost=cost,harmed=harms,bad=bad))
    return dict(winner=best,winner_cost=minimum,parent_cost=initial,trials=logs,rollouts=6)
