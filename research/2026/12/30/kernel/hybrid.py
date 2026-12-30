"""Compose a measured-delay fit with basis growth inside one guarded budget."""
import numpy as np
import splitfit as s
import echoid as e

def propose(parent,x,reference,budget=6):
    base=s._rollout(parent,x)
    errors=s._scores(base,reference)
    cur=minimum=float((errors/s.UNITS).mean())
    winner=parent
    tested=[]
    result=e._identify(x,reference) if cur else None
    queue=[]
    if result:
        force,info,decay=result
        q=reference['q'][:,:-1:8].ravel()
        v=reference['v'][:,:-1:8].ravel()
        target=(np.diff(reference['v'],axis=1)*s.HZ-parent['beta']*reference['f'])[:,::8].ravel()
        terms,coeff,_=s._refine_profile(q,v,target,np.ones_like(v),np.array(parent['terms']))
        fit=dict(parent,terms=terms.tolist(),weights=coeff.tolist())
        retimed=dict(fit,d=info['delay'],on=info['on'],off=decay[0],force=force)
        queue.extend([('timing',retimed),('fit',fit)])
    if cur:
        split,extra,_=s._reference_proposals(parent,x,reference)
        queue.extend([('basis',p[1]) for p in extra]+[('split',p[0]) for p in split])
    seen={s._digest(parent)}
    for kind,candidate in queue:
        if len(tested)>=budget-1:break
        key=s._digest(candidate)
        if key in seen:continue
        seen.add(key)
        states=s._rollout(candidate,x)
        a=s._scores(states,reference)
        assert np.isfinite(a).all()
        value=float((a/s.UNITS).mean())
        harm=np.flatnonzero((a>errors).any(1)).tolist()
        bad=s._exceeded(states)
        tested.append(dict(method=kind,model=candidate,cost=value,harmed=harm,bad=bad))
        if value<minimum and not harm and not bad:
            minimum,winner=value,candidate
    return dict(parent_digest=s._digest(parent),winner=winner,winner_cost=minimum,
                trials=tested,rollouts=1+len(tested),parent_cost=cur)
