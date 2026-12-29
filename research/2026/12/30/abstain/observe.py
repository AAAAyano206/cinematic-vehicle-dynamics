from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'2026-12-30-truststep'))
from expand import *
W=Path(__file__).resolve().parent
B=W/'results'
prev=read(SAVE/'expand.json')
source=prev['rows'][key]
root=source['deployed']['prior']
base=source['programs'][root]
arms=('learn','cut','merge','reset','local','random')

def design(x):
    # First outward separation and placements 4, 12, 20 ms later.
    q=roll(base,x)[0]['q']
    off=((q<=0)&(np.maximum.accumulate(q,1)>0)).argmax(1)
    assert min(off)>0
    t=off+np.array([20,58,96])[:,None]
    xx=np.tile(x,(3,1))
    pilot=drive(base,xx,HZ,t.ravel(),np.full(len(xx),-3.))[0]['q']
    offsets=np.arange(112,481,16)
    times=off[None,:,None]+offsets
    samples=pilot[np.arange(len(xx))[:,None],np.tile(times[0],(3,1))].reshape(3,len(x),-1)
    z=samples*base['powers'][0]
    a=np.sin(z);b=samples*np.cos(z)
    det=abs(a[:,:,:,None]*b[:,:,None,:]-b[:,:,:,None]*a[:,:,None,:])
    assert np.all(samples<0)
    rng=np.random.default_rng(24019)
    plans=[]
    for i in range(len(x)):
        best=np.unravel_index(det[:,i].argmax(),det[:,i].shape)
        other=(rng.integers(3),*rng.choice(len(offsets),2,replace=False))
        for k,u,v in (best,other):
            plans.append([i,int(t[k,i]),int(times[0,i,u]),int(times[0,i,v]),float(det[k,i,u,v])])
    return plans

def measure(plans,x):
    controls,inv=np.unique(np.array(plans)[:,:2].astype(int),axis=0,return_inverse=True)
    xx=x[controls[:,0]]
    kicks=np.column_stack([controls[:,1],np.full(len(xx),-3.)])
    a=plant().trace(task,xx,HZ,kicks)
    i=inv.reshape(-1,1);t=np.array(plans)[:,2:4].astype(int)
    assert (t>np.array(plans)[:,1,None]).all()
    p=a['q'][i,t]
    assert np.all(p<0) and (a['f'][i,t]==0).all()
    acc=(a['v'][i,t+1]-a['v'][i,t])*HZ
    eps=np.repeat(np.random.default_rng(11908).normal(0,.4,(24,2)),2,axis=0)
    return dict(plans=plans,unique=len(xx),p=p.tolist(),acc=acc.tolist(),noise=eps.tolist())

def points(data,g,random,drift):
    p,y,eps=[np.array(data[a])[int(random)::2] for a in ('p','acc','noise')]
    y+=eps
    if drift:y[:8]+=8*np.sin(3*p[:8])
    return np.stack([p,y],-1)[8*g:8*g+8].reshape(-1,2)

def mix(now,old,weight):
    return np.vstack([np.tile(now,(4,1)),np.tile(old,(round(weight*4),1))]).T

def vote(now,old,m):
    if not len(old):return 0.,[]
    # Hold out both positions of each current trajectory together.
    vals=[]
    for weight in (0.,.25,1.):
        losses=[]
        for i in range(8):
            mask=np.arange(16)//2==i
            p,y=mix(now[~mask],old,weight)
            w=m['powers'][0]
            z=np.sin(p*w)
            b=z@y/(z@z)
            jac=b*p*np.cos(p*w)
            jac-=z*(z@jac)/(z@z)
            u=w+jac@(y-z*b)/(jac@jac)
            col=np.sin(p*u)
            pred=np.sin(now[mask,0]*u)*(col@y/(col@col))
            losses.append(float(np.mean((pred-now[mask,1])**2)))
        vals.append(dict(weight=weight,losses=losses,mean=float(np.mean(losses))))
    return min(vals,key=lambda a:a['mean'])['weight'],vals

def propose(m,p,y,seed):
    pool=makepool(m,p,y,seed)
    freqs=[a['m']['powers'][0]for a in pool]
    order=np.argsort([a['x'][0]for a in pool])
    w=m['powers'][0]
    new,diag=extrapolate([(freqs[i],float(np.exp(pool[i]['x'][0])))for i in order[:6]],w,
                        max(abs(np.array(freqs)-w)),p,y)
    selected=[pool[i]['m']for i in order[:6-len(new)]]
    for u in new:
        col=np.sin(p*u)
        selected.append(dict(m,powers=[u],weights=[float(col@y/(col@col))]))
    assert len(selected)==6
    return selected,diag

def train(data,drift,val,truth):
    archive={root:base};cost={root:source['cost'][root]}
    deploy={'prior':root};logs=[];heads={a:root for a in arms}
    old=np.empty((0,2))
    for g in range(3):
        now=points(data,g,False,drift)
        parent=heads['learn']
        alpha,cv=vote(now,old,archive[parent])
        for arm in arms:
            start=parent if arm in ('learn','merge','cut') else root if arm=='reset' else heads[arm]
            weight={'learn':alpha,'merge':1.}.get(arm,0.)
            p,y=mix(points(data,g,arm=='random',drift),old,weight)
            seed=13800+g+100*(arm=='reset')
            selected,diag=propose(archive[start],p,y,seed)
            trials=[]
            for m in selected:
                h=digest(m);archive[h]=m
                a,bad,_=roll(m,val)
                cost[h]=float((scores(a,truth)/[.1,1.,1000.,1.,10.]).mean())+1e6*bad
                trials.append(h)
            winner=min([heads[arm] if arm=='reset' else start]+trials,key=cost.get)
            heads[arm]=deploy[arm+str(g+1)]=winner
            logs.append(dict(g=g+1,arm=arm,weight=weight,cv=cv if arm=='learn'else [],seed=seed,
                            parent=start,trials=trials,winner=winner,diag=diag))
        old=np.vstack([old,now])
    fixed=copy.deepcopy(prev['rows']['21'])
    fixed['deployed']={name:fixed['deployed']['prior']for name in deploy}
    return {key:dict(base=source['base'],programs=archive,cost=cost,runs=logs,deployed=deploy),'21':fixed}

if __name__=='__main__':
    assert not (B/'lock.json').exists()
    start=time.monotonic()
    assert source['cost'][source['deployed']['local3']]<source['cost'][source['deployed']['learn3']]
    x,val=np.array(flight['x']),np.array(flight['validation'])
    data=measure(design(x),x)
    truth=plant().trace(task,val,HZ)
    out={k:train(data,k=='drift',val,truth)for k in ('clean','drift')}
    write(B/'lock.json',dict(rows=out,data=data,code=sha(W/'observe.py'),parent=sha(SAVE/'expand.json'),seconds=time.monotonic()-start))
    print(read(B/'lock.json')['seconds'],data['unique'])
    for k,r in out.items():
        print(k,[(a['weight'],[round(v['mean'],3)for v in a['cv']]) for a in r[key]['runs'] if a['arm']=='learn'])
        print([round(r[key]['cost'][r[key]['deployed'][a+'3']],6)for a in arms])
