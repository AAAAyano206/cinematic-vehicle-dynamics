from rival import Rival,correct
import numpy as np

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

def experiment(x,a,trace,t):
    ids=np.flatnonzero(np.arange(48)%4!=3)
    q,v,f=[a[k][ids,:900]for k in ('q','v','f')]
    M=np.stack([q,v,q*x[ids,0,None],v*x[ids,1,None],np.maximum(q,0)**2],-1)
    use=q>0
    err=np.where(use,abs(f-M@np.linalg.lstsq(M[use],f[use],rcond=None)[0]),0.)
    X=np.stack([q,v,f,np.indices(q.shape)[1],err,abs(v),np.maximum.accumulate(q,1)],-1)
    X/=np.max(abs(X),axis=(0,1))+1e-9
    def measure(i,k):
        row=ids[i];impulse=-1. if v[i,k]>0 else 1.
        b=trace(t,x[row:row+1],4800,np.array([[k,impulse]]))
        for key in a:assert np.array_equal(a[key][row,:k+1],b[key][0,:k+1])
        def diff(field):
            return (b[field][0,k+1:k+385]-a[field][row,k+1:k+385])/impulse
        assert abs(diff('v')[0]-1)<1e-9
        return np.stack([diff('q')*10,diff('v')*.1,diff('f')/10000],-1)
    pilot=np.argsort(-err.max(1))[:4].tolist()
    start=np.maximum(1,err.argmax(1)[pilot]).tolist()
    observed=[measure(i,k)for i,k in zip(pilot,start)]
    result={}
    rng=np.random.default_rng(8317)
    rest=rng.choice([i for i in range(36)if i not in pilot],8,replace=False)
    when=rng.integers(1,900,8)
    for name in ('active','disagree','amplitude','distance','random'):
        I,K,B,log=pilot.copy(),start.copy(),observed.copy(),[]
        rival=name in ('active','disagree')
        if rival:
            full=[a[key][ids,:1536] for key in ('q','v','f')]
            agent=Rival(x[ids],*full,pilot)
            def update(i,k,obs):
                agent.add(i,k,obs,-1 if v[i,k]>0 else 1,*full)
            for entry in zip(I,K,B):update(*entry)
        for step in range(8):
            Y=np.log1p(abs(np.array(B)[:,:,2]).max(1)*10000)
            data=X[I,K]
            code=fit(data,Y)if name=='amplitude' else []
            remain=np.array([i for i in range(36)if i not in I])
            if rival:
                remain=np.setdiff1d(remain,agent.test)
                U=agent.uncertainty()
                score=U
                ok=False
                if name=='active':
                    stats,code,ok=correct(U,data,np.array(agent.rewards),fit)
                    if ok:
                        pred=sum(w*np.prod(X[:,:,term],axis=2)for term,w in code)
                        score=U*(1+np.tanh((pred-stats[0])/(stats[1]+1e-9)))
                r,k=np.unravel_index(score[remain,1:].argmax(),score[remain,1:].shape)
                i,k=int(remain[r]),int(k+1)
                code=dict(terms=code,accepted=ok,disagreement=float(U[i,k]))
            elif name=='random':i,k=int(rest[step]),int(when[step])
            else:
                if not code or step%4==0:
                    score=np.minimum.reduce([np.sum((X-u)**2,axis=-1)for u in data])
                else:
                    score=sum(w*np.prod(X[:,:,term],axis=2)for term,w in code)
                r,k=np.unravel_index(score[remain,1:].argmax(),score[remain,1:].shape)
                i,k=int(remain[r]),int(k+1)
            I.append(i);K.append(k);B.append(measure(i,k));log.append(code)
            if rival:update(i,k,B[-1])
        blocks=np.array(B);ix=ids[I];k=np.array(K);impulse=np.where(v[I,K]>0,-1.,1.)
        basis=np.linalg.svd(blocks.reshape(-1,3),full_matrices=False)[2]
        modes=[]
        for coeff in basis:
            coeff=coeff*np.sign(coeff[np.argmax(abs(coeff))])
            z=blocks@coeff
            cov=np.mean(z[:,:-1]*z[:,1:])
            pole=float(np.clip(cov/(np.mean(z[:,:-1]**2)+1e-15),0,.999))
            modes.append(dict(coeff=coeff.tolist(),pole=pole,energy=float(np.mean(z*z))))
        result[name]=dict(reward=agent.rewards if rival else [],reserved=ids[agent.test].tolist() if rival else [],programs=log,coverage=int((abs(blocks[:,:,2]).max(1)>1e-10).sum()),ids=ix.tolist(),times=k.tolist(),impulse=impulse.tolist(),modes=modes,
           response=blocks[:,::12].tolist())
    return result
