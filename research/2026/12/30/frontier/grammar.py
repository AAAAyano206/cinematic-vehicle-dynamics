"""Counterfactual measurement study, never a new physical-system holdout."""
from causal import *
def platform():
    ms,_,rule=start_programs()
    trace=lab.rig().trace
    x,val=np.array(psi_inputs['x']),np.array(psi_inputs['validation'])
    pilot=roll(psi0,x)[0]
    ref=trace('psi',x,hz)
    truth=trace('psi',val,hz)
    parents=read(RESULT/'causal.json')['cache']
    return ms,rule,pilot,ref,val,truth,parents

def generate(ctx,seed,n,shift=False):
    ms,rule,pilot,ref,val,truth,parents=ctx
    rng=np.random.default_rng(seed)
    out=[]
    for index in range(n):
        g=index%3
        ii=np.arange(g*8,g*8+8)[:,None]
        t=np.stack([rng.choice(np.flatnonzero(pilot['q'][i,:-1]<-.002),8,replace=False)for i in ii[:,0]])
        q=ref['q'][ii,t];v=ref['v'][ii,t]
        acc=(ref['v'][ii,t+1]-v)*hz-psi0['beta']*ref['f'][ii,t]
        sigma=rng.uniform(.1,1.)
        magnitude=float(rng.choice([0.,0.,1.,3.,6.,10.]))
        phase=rng.uniform(-np.pi,np.pi)
        if shift:
            bias=magnitude*(np.sin(phase)+np.tanh(v/2))
        else:
            bias=magnitude*np.sin(rng.uniform(1.,9.)*q+phase)
        y=acc+rng.normal(0,sigma,q.shape)+bias
        z=np.stack([q,v,y],-1).reshape(-1,3)
        m,_=search(z,np.zeros(2))
        def residual(s):
            a,b,c=s['weights'];u,w=s['terms'][0]
            return (z[:,2]-a-b*z[:,1]-c*np.tanh((z[:,0]-u)/w)).reshape(8,8)
        e=residual(m)
        X=[]
        for parent in ms:
            p=residual(parent)
            def L(x):return float(np.log(max(x,1e-14)))
            X.append([L(parents[digest(parent)][0]['cost']),L(np.linalg.norm(e)),L(np.linalg.norm(p)),
                 L(np.linalg.norm(p)/np.linalg.norm(e)),L(np.linalg.norm(point(m)-point(parent))),
                 L(np.std(e.mean(1))),L(np.std(np.linalg.norm(e,axis=1))),L(np.linalg.norm(np.array(m['weights'])-parent['weights']))])
        out.append(dict(seed=seed,index=index,g=g+1,t=t.tolist(),z=z.tolist(),model=m,x=X))
    return out

def label(ctx,env,cache):
    ms,_,_,_,val,truth,parents=ctx
    h=digest(env['model'])
    if h not in cache:cache[h]=branch(env['model'],truth,val)
    costs=[]
    for m in ms:
        direct=parents[digest(m)]
        costs.append([choose(direct[0],trial)['cost']for trial in (cache[h],direct)])
    return dict(env,costs=costs)

def arrays(records):
    X=np.concatenate([r['x'] for r in records])
    Y=np.log(np.concatenate([r['costs']for r in records]))
    return X,Y-Y.min(1,keepdims=True)

LEAVES=list(range(8))
def calc(t,X):
    if isinstance(t,int):return X[:,t]
    op,i,j=t
    a,b=calc(i,X),calc(j,X)
    if op=='mul':return a*b
    if op=='sub':return a-b
    if op=='add':return a+b
    raise ValueError(op)

def prediction(rule,X):
    return (((calc(rule['term'],X)-rule['threshold'])*rule['sign'])>0).astype(int)

def fit(records,prior):
    X,R=arrays(records);n=len(X)
    # Only prior program syntax is inherited. Current outcomes fit all coefficients.
    previous=prior['rule']['term'] if prior is not None else 0
    forecast=prediction(prior['rule'],X)if prior else (X[:,0]<-5.965688809917358).astype(int)
    residual=R[np.arange(n),forecast]*(1-2*forecast)
    candidates=[]
    for a in LEAVES+[previous]:
        for b in LEAVES:
            if a==b:continue
            for op in ('mul','sub','add'):
                expr=[op,a,b]
                z=calc(expr,X);z=z-z.mean()
                score=float(abs(z@residual)/max(np.linalg.norm(z),1e-14))
                candidates.append((score,expr))
    distinct=[]
    for _,t in sorted(candidates,key=lambda r:-r[0]):
        if t not in distinct:distinct.append(t)
    basis=LEAVES+distinct[:8]
    # Choose complete decision stumps by leave-one-environment-out regret.
    def optimize(z,r):
        order=np.argsort(z);v=z[order];loss=r[order]
        gaps=np.flatnonzero(v[:-1]<v[1:])+1
        pos=np.r_[0,gaps,len(v)]
        threshold=np.r_[v[0]-1,(v[gaps-1]+v[gaps])/2,v[-1]+1]
        sums=np.vstack([np.zeros(2),loss.cumsum(0)])
        left=sums[pos];right=sums[-1]-left
        costs=left+right[:,::-1]
        i,j=np.unravel_index(costs.argmin(),costs.shape)
        return float(threshold[i]),1 if j==0 else -1
    leaderboard=[]
    for term in basis:
        z=calc(term,X);loss=[]
        for j in range(len(records)):
            use=np.arange(n)//3!=j
            th,sign=optimize(z[use],R[use])
            pred=((z[~use]-th)*sign>0).astype(int)
            loss.append(float(R[~use][np.arange(3),pred].mean()))
        th,sign=optimize(z,R)
        leaderboard.append(dict(term=term,threshold=th,sign=sign,mean=float(np.mean(loss)),worst=max(loss)))
    winner=min(leaderboard,key=lambda r:(r['mean'],r['worst']))
    return dict(rule=winner,attempted=len(candidates),board=leaderboard)

def select(pool,history,rule,rng):
    scores=[]
    for env in pool:
        X=np.array(env['x'])
        votes=[(X[:,0]<rule['threshold']).astype(int),np.full(3,int(env['g']>1)),np.ones(3,int)]
        votes.extend(prediction(m['rule'],X)for m in history)
        scores.append(float(np.var(votes,axis=0).sum()))
    order=np.lexsort((rng.random(len(pool)),-np.array(scores)))
    return list(map(int,np.r_[order[:4],rng.choice(order[4:],4,replace=False)])),scores

def train_meta():
    initial=read(RESULT/'causaltest.json')
    assert not initial['passed'] and initial['comparison']['parent']['mistakes']==0
    ctx=platform()
    rng=np.random.default_rng(58102)
    datasets=[];random=[];history=[];randhistory=[];logs=[];cache={}
    for g in range(3):
        pool=generate(ctx,58110+g,24)
        ix,values=select(pool,history,ctx[1],rng)
        rand=list(map(int,rng.choice(24,8,replace=False)))
        active=[label(ctx,pool[i],cache) for i in ix]
        datasets+=active;random+=[label(ctx,pool[i],cache)for i in rand]
        methods=dict(learn=fit(datasets,history[-1]if history else None),cut=fit(datasets,None),
                     reset=fit(active,None),random=fit(random,randhistory[-1]if randhistory else None))
        history.append(methods['learn']);randhistory.append(methods['random'])
        logs.append(dict(g=g+1,pool=pool,active=ix,random=rand,disagreement=values,methods=methods))
    return dict(logs=logs,active=datasets,random=random,cache=cache,original=ctx[1])

if __name__=='__main__':
    assert not (RESULT/'grammar.json').exists()
    st=time.monotonic()
    out=train_meta()
    out.update(code=sha(HERE/'grammar.py'),parent=sha(RESULT/'causaltest.json'),seconds=time.monotonic()-st)
    write(RESULT/'grammar.json',out)
    print(out['seconds'],len(out['cache']))
    for g in out['logs']:
        print(g['g'],[(k,m['rule']['term'])for k,m in g['methods'].items()])
