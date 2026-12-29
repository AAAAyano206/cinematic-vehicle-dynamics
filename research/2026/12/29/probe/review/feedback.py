"""Diagnostic on already unsealed systems. No query outcomes used in the policy."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(D/'holdout'),str(D.parent/'2026-12-29-events/code')]
from common import *
from plant import trace

def fit(X,y):
    # Grow a utility model by composing features selected on the residual.
    pool={(j,):X[:,j]for j in range(X.shape[1])}
    code=[];err=y-y.mean()
    for _ in range(4):
        def gain(term):
            b=pool[term]
            return abs(b@err)/(np.linalg.norm(b-b.mean())+.01)
        term=max(pool,key=gain)
        if gain(term)<1e-7:break
        z=pool[term]-pool[term].mean()
        w=float(z@err/(z@z+.01));err-=w*z
        code.append((term,w))
        for j in range(X.shape[1]):pool[term+(j,)]=pool[term]*X[:,j]
    return code

def run(task,seed):
    x,p,_=inputs(seed);x=np.vstack([x,p[:24]])[np.arange(48)%4!=3]
    a=trace(task,x,4800)
    q,v,f=[a[k][:,:900] for k in ('q','v','f')]
    M=np.stack([q,v,q*x[:,0,None],v*x[:,1,None],np.maximum(q,0)**2],-1)
    use=q>0
    err=np.where(use,abs(f-M@np.linalg.lstsq(M[use],f[use],rcond=None)[0]),0.)
    rows,ticks=np.indices(q.shape)
    X=np.stack([q,v,f,ticks,err,abs(v),np.maximum.accumulate(q,1)],-1)
    X/=np.max(abs(X),axis=(0,1))+1e-9
    def apply(i,k):
        b=trace(task,x[i],4800,np.column_stack([k,np.where(v[i,k]>0,-1.,1.)]))
        delta=(b['f']-a['f'][i])[np.arange(len(i))[:,None],k[:,None]+1+np.arange(384)]
        return abs(delta).max(1)
    pilot=np.argsort(-err.max(1))[:4];time=np.maximum(1,err.argmax(1)[pilot])
    y=apply(pilot,time)
    used=set(pilot.tolist());data=[*X[pilot,time]];values=list(y)
    rng=np.random.default_rng(8317)
    log=[]
    for step in range(8):
        code=fit(np.asarray(data),np.log1p(values))
        score=np.zeros(q.shape)
        for term,w in code:score+=w*np.prod(X[:,:,term],axis=2)
        remain=np.array([i for i in range(36) if i not in used])
        if not code or step%4==0:
            # If observations are silent, seek a distinct reachable state.
            score=np.minimum.reduce([np.sum((X-u)**2,axis=-1)for u in data])
        r,k=np.unravel_index(score[remain,1:].argmax(),score[remain,1:].shape)
        i=int(remain[r]);k=int(k+1)
        y=apply(np.array([i]),np.array([k]))[0]
        data.append(X[i,k]);values.append(y);used.add(i)
        log.append(dict(code=code,row=i,tick=k,response=float(y)))
    rest=np.array([i for i in range(36) if i not in pilot])
    ids=rng.choice(rest,8,replace=False)
    random=apply(ids,rng.integers(1,900,8))
    return dict(task=task,pilot=values[:4],log=log,active=int((np.array(values)>1e-6).sum()),
                matched_random=int((np.array(values[:4]+list(random))>1e-6).sum()))
p=read(D/'results/predictions.json')
rows=[run(r['task'],s)for r,s in zip(p['rows'],[k for seed in p['seeds']for k in np.random.SeedSequence(seed).spawn(2)])]
write(D/'results/feedback.json',rows)
for r in rows:print(r['task'],r['active'],r['matched_random'],[len(v['code']) for v in r['log']])
