from pathlib import Path
import runpy,inspect,itertools
env=runpy.run_path(str(Path(__file__).resolve().parent.parent/'2026-12-30-retention/grade.py'))
globals().update({k:v for k,v in env.items() if not k.startswith('__')})
WORK=Path(__file__).resolve().parent
SAVE=WORK/'results'
def pulses():
    text=inspect.getsource(roll).replace('m,x,hz=HZ','m,x,hz,t,dv')
    mark='        q[:,k+1]=p+v[:,k+1]/hz'
    assert text.count(mark)==1
    ns=dict(env)
    exec(text.replace(mark,'        v[t==k,k+1]+=dv[t==k]\n'+mark),ns)
    return ns['roll']
drive=pulses()

def schedule(m,x,hz,choices):
    q=roll(m,x,hz)[0]['q'][:,:-1]
    free=(q<=0)&(np.maximum.accumulate(q,axis=1)>0)
    assert free.any(1).all()
    begin=free.argmax(1)
    end=np.where((q>0)&(np.arange(q.shape[1])>begin[:,None]),np.arange(q.shape[1]),q.shape[1]-1).min(1)
    ts=np.array([begin+np.floor((end-begin)*ratio).astype(int) for ratio,_ in choices])
    assert free[np.arange(len(x)),ts].all()
    return ts.ravel(),np.repeat([v for _,v in choices],len(x))

def ask0(m,x):
    choices=list(itertools.product([.1,.5,.9],[-4.,-2.,2.,4.]))
    t,dv=schedule(m,x,HZ,choices)
    xx=np.tile(x,(len(choices),1))
    a,b=[drive(dict(m,gate=g),xx,HZ,t,dv)[0]['f'] for g in ('full','reset')]
    diff=np.sqrt(((a-b)**2).mean(1)).reshape(len(choices),-1).mean(1)
    return dict(choices=choices,disagreement=diff.tolist(),active=int(diff.argmax()),
        random=int(np.random.default_rng(7831).integers(len(choices))))

def makepool(m,p,y,seed):
    w=m['powers'][0];b=m['weights'][0]
    z=np.sin(p*w);res=y-z*b
    jac=b*p*np.cos(p*w)
    jac-=z*(z@jac)/(z@z)
    step=(jac@res)/(jac@jac)
    pool=[]
    for a in np.random.default_rng(seed).uniform(.25,2.,72):
        u=w+step*a
        col=np.sin(p*u);coef=col@y/(col@col)
        e=y-col*coef
        ratio=np.linalg.norm(e)/np.linalg.norm(res)
        features=[np.log(max(ratio,1e-14)),a-1,abs(a-1),
            np.linalg.norm(res-jac*step*a)/np.linalg.norm(res),
            np.linalg.norm(e-res+jac*step*a)/np.linalg.norm(res),step*a/w]
        pool.append(dict(x=list(map(float,features)),m=dict(m,powers=[float(u)],weights=[float(coef)])))
    return pool

def synthesize(history,pool,terms):
    X=np.array([a['x'] for a in pool])
    if not history:return X[:,0],dict(terms=[],weights=[])
    H=np.array([a['x'] for a in history])
    y=np.array([a['gap']for a in history])
    def col(M,t):return M[:,list(t)].prod(1)
    def fit():
        A=np.column_stack([np.ones(len(H))]+[col(H,t)for t in terms])
        w=np.linalg.lstsq(A,y,rcond=1e-7)[0]
        return y-A@w,w
    e,_=fit()
    candidates=[(j,)for j in range(H.shape[1])]+[t+(j,)for t in terms for j in range(H.shape[1])]
    candidates+=[(i,j)for i in range(H.shape[1]) for j in range(i,H.shape[1])]
    def rank(t):
        v=col(H,t);v=v-v.mean()
        return abs(v@e)/(np.linalg.norm(v)+1.e-12)
    choice=max([t for t in candidates if t not in terms],key=rank)
    terms.append(choice)
    _,w=fit()
    gap=np.column_stack([np.ones(len(X))]+[col(X,t)for t in terms])@w
    return X[:,0]+np.clip(gap,-2,2),dict(terms=copy.deepcopy(terms),weights=w.tolist(),learned_from=len(H))

def train0():
    old=read(OUT/'phase.json')['rows'][key]
    losses=[g for g in '123' if old['cost'][old['deployed']['cut'+g]]<old['cost'][old['deployed']['learn'+g]]]
    assert losses
    lock=read(OUT/'lock.json')
    x,val=np.array(flight['x']),np.array(flight['validation'])
    trace=plant().trace
    _,p,y=build(x,trace(task,x,HZ),lock['curves'][0])
    truth=trace(task,val,HZ)
    root=old['deployed']['prior']
    archive={root:old['programs'][root]};cost={root:old['cost'][root]}
    parent=reset=legacy=root
    deploy={'prior':root};logs=[];terms=[];history=[];scale=1.
    for g in range(1,4):
        for arm in ('learn','cut','reset','legacy'):
            start={'reset':root,'legacy':legacy}.get(arm,parent)
            seed=33200+g+(100 if arm=='reset' else 0)
            pool=makepool(archive[start],p,y,seed)
            score,formula=synthesize(history if arm=='learn' else [],pool,terms)
            if arm=='legacy':
                score=np.array([abs(t['x'][1]+1-scale)for t in pool])
                formula=dict(scale=scale)
            trials=[]
            for i in np.argsort(score)[:6]:
                row=pool[i];m=row['m'];h=digest(m)
                a,bad,_=roll(m,val)
                cost[h]=float((scores(a,truth)/[.1,1.,1000.,1.,10.]).mean())+1e6*bad
                archive[h]=m
                trials.append(dict(k=h,i=int(i)))
                if arm=='learn':
                    history.append(dict(x=row['x'],gap=float(np.log(cost[h]/cost[start])-row['x'][0])))
            winner=min([reset if arm=='reset' else start]+[t['k']for t in trials],key=cost.get)
            deploy[arm+str(g)]=winner
            if arm=='reset':reset=winner
            if arm=='legacy':
                scale=next((pool[t['i']]['x'][1]+1 for t in trials if t['k']==winner),scale*.5)
                legacy=winner
            logs.append(dict(arm=arm,g=g,parent=start,seed=seed,formula=formula,pool=pool,
                             scores=score.tolist(),trials=trials,winner=winner))
        parent=deploy['learn'+str(g)]
    fixed=lock['rows']['21']
    fixed['deployed']={k:fixed['deployed']['prior']for k in deploy}
    return dict(trigger=losses,rows={key:dict(base=old['base'],deployed=deploy,programs=archive,
        cost=cost,runs=logs),'21':fixed},policy=ask0(archive[parent],x))
if __name__=='__main__':
    assert not (SAVE/'lock.json').exists()
    start=time.monotonic()
    result=train0()
    result.update(seconds=time.monotonic()-start,code=sha(WORK/'method.py'),parent=sha(OUT/'phase.json'))
    write(SAVE/'lock.json',result)
    r=result['rows'][key]
    print(result['seconds'],result['policy'])
    for row in r['runs']:print(row['arm'],row['g'],row['formula'],r['cost'][row['winner']])
