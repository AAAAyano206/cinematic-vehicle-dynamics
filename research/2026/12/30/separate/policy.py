"""Train on one source package. No target metadata or evaluation library."""
import numpy as np

def features(x,a,b):
    d={'k':x[:,0],'c':x[:,1],'initial':x[:,2]*10}
    for label,u in [('old',a),('new',b),('delta',{k:b[k]-a[k]for k in a})]:
        for k,z in u.items():
            peak=abs(z).max(1)
            d[label+'_'+k+'_peak']=peak
            d[label+'_'+k+'_time']=abs(z).argmax(1)/4800.
            d[label+'_'+k+'_rms']=np.sqrt((z*z).mean(1))
            d[label+'_'+k+'_final']=z[:,-1]
        d[label+'_impulse']=u['f'].sum(1)/4800
        d[label+'_flight']=(u['q']<=0).mean(1)
    return d

def value(d,t):
    if isinstance(t,str):return d[t]
    op,a,b=t
    u=value(d,a);v=value(d,b)
    return {'ratio':lambda:u/(1+abs(v)),'product':lambda:u*v,'difference':lambda:u-v}[op]()

def fire(d,policy):
    out=np.zeros(len(d['k']),bool)
    for expr,direction,t in policy:
        out|=direction*value(d,expr)>t
    return out

def fit(d,errors):
    old,new=errors
    good=(new<old).any(1)&(new<=old).all(1)
    harm=(new>old).any(1)
    active=good|harm
    def metric(m):
        return [int(sum(m&harm)),-int(sum(m&good))]
    def propose(parent,memory,g):
        prev=fire(d,parent)
        keep=metric(prev)
        best=parent
        # Rank features by association with remaining positives vs. harmful cases.
        missing=good&~prev
        def signal(expr):
            z=value(d,expr)
            if not missing.any() or not harm.any():return 0.
            return float(abs(z[missing].mean()-z[harm].mean())/(1e-9+z[active].std()))
        pool=list(d)+memory
        order=sorted(pool,key=signal,reverse=True)
        rng=np.random.default_rng([7345,g])
        trials=[]
        for i in range(6):
            if not memory:
                expr=order[int(rng.choice(np.arange(i*3,i*3+3)))]
            else:
                anchor=sorted(memory,key=signal,reverse=True)[i%len(memory)]
                other=order[int(rng.integers(0,12))]
                expr=[['difference','ratio','product'][i%3],anchor,other]
            z=value(d,expr)
            assert np.isfinite(z).all()
            cuts=np.quantile(z[active],np.linspace(0,1,32))
            options=[(metric(prev|(sign*z>sign*c)),[expr,sign,float(sign*c)])for sign in (-1,1)for c in cuts]
            score,clause=min(options,key=lambda v:v[0])
            trials.append(dict(clause=clause,score=score,thresholds=len(options),signal=signal(expr)))
            if score<keep:best=parent+[clause];keep=score
        return best,dict(parent=parent,policy=best,trials=trials,score=keep,
                         missed=np.flatnonzero(missing).tolist(),selected=np.flatnonzero(fire(d,best)&active).tolist())
    policies={};logs={};memory=[];parent=[];restart=[]
    for g in range(1,4):
        if g>1:policies[f'cut{g}'],logs[f'cut{g}']=propose(parent,[],g)
        parent,log=propose(parent,memory,g)
        policies[f'learn{g}']=parent;logs[f'learn{g}']=log
        memory.extend(t['clause'][0]for t in log['trials'])
        fresh,l=propose([],[],g)
        if metric(fire(d,fresh))<metric(fire(d,restart)):restart=fresh
        policies[f'reset{g}']=restart;logs[f'clean{g}']=l
    return dict(policies=policies,logs=logs,positives=np.flatnonzero(good).tolist(),harm=np.flatnonzero(harm).tolist())
