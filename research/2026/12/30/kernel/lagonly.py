"""Fixed-lag linear control without estimation of the hidden recursion."""
import numpy as np
import splitfit as s

def propose(parent,x,reference,budget=6):
    q,v,f=reference['q'][:,:-1],reference['v'][:,:-1],reference['f']
    a,b=x[:,:2].T
    eligible=(q>0)&(f>0)
    signal=f-(a[:,None]*q*(parent['force'][0]+q*parent['force'][1])+b[:,None]*v*parent['force'][2])
    baseline=s._rollout(parent,x)
    errors=s._scores(baseline,reference)
    current=float(np.mean(errors/s.UNITS))
    winner,minimum=parent,current
    ranked=[]
    for lag in range(1,145):
        feature=b[:,None]*v[:,:-lag]*eligible[:,:-lag]
        mask=eligible[:,lag:]
        corr=np.sum(feature*signal[:,lag:]*mask)
        size=np.sum(feature**2*mask)
        ranked.append((float(corr*corr/max(size,1e-18)),lag))
    trials=[]
    for _,lag in sorted(ranked,reverse=True)[:budget-1]:
        candidate=dict(parent,d=lag)
        a=s._rollout(candidate,x)
        err=s._scores(a,reference)
        bad=s._exceeded(a)
        harms=(err>errors).any(1)
        score=float(np.mean(err/s.UNITS))
        if not bad and not harms.any() and score<minimum:
            winner,minimum=candidate,score
        trials.append(dict(lag=lag,cost=score,harmed=int(harms.sum())))
    return dict(parent_digest=s._digest(parent),winner=winner,winner_cost=minimum,rollouts=len(trials)+1,trials=trials)
