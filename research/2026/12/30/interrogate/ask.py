from pathlib import Path
import sys,inspect,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'2026-12-30-switching'))
from switch import *
P=Path(__file__).resolve().parent
O=P/'results'
prev=read(R/'lock.json')['rows']['21']
original,geom=[prev['programs'][prev['deployed'][k]] for k in ('learn3','geometry')]
data=read(F/'results/lock.json')['rows']['21']

def sim():
    src=inspect.getsource(integrate).replace('m,x,hz=HZ','m,x,hz,k,release')
    marker='        q[:,k+1]=p+v[:,k+1]/hz'
    assert src.count(marker)==1
    ns=dict(np=np,HZ=HZ)
    src=src.replace('hz,k,release','hz,trigger,release')
    exec(src.replace(marker,'        v[trigger==k,k+1]-=12.\n        v[release==k,k+1]+=12.\n'+marker),ns)
    return ns['integrate']
fast=sim()

def times(x,hz,policies):
    pilot=integrate(original,x,hz)[0]['q']
    starts=[]
    for mm,delay in policies:
        onset=(pilot>.001*mm).argmax(1)
        onset=np.where(onset>0,onset,pilot.argmax(1))
        assert np.all((onset>0)&(onset+62*(hz//HZ)<pilot.shape[1]))
        starts.append(onset-1)
    k=np.array(starts)
    return k,k+np.array(policies)[:,1,None]*(hz//HZ)

def window(k,hz):
    factor=hz//HZ
    return k[:,None]+1+original['d']*factor+np.arange(8*factor)

def ask(x):
    policies=list(itertools.product([1,2,3,4,5,6,7,8],[1,2,3,4,6,8]))
    k,r=times(x,HZ,policies)
    xx=np.tile(x,(len(policies),1))
    ii=np.arange(len(xx))
    f1,f2=[fast(m,xx,HZ,k.ravel(),r.ravel())[0]['f'] for m in (original,geom)]
    gap=abs(f1-f2)[ii[:,None],window(k.ravel(),HZ)].reshape(len(policies),len(x),8)
    values=gap.mean((1,2))
    rand=int(np.random.default_rng(6601).integers(len(policies)))
    return dict(policies=policies,values=values.tolist(),active=int(values.argmax()),
                prior=policies.index((6,2)),random=rand)

def features(p,s,terms):
    return np.column_stack([np.ones_like(p),s]+[np.tanh((p-c)/w)for c,w in terms])

def refit(p,s,y,terms):
    X=features(p,s,terms)
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    return X,coef,y-X@coef

def rewrite(parent,p,s,y,alpha,rng):
    choices=[]
    for size in range(1,len(parent['terms'])+1):
        for terms in itertools.combinations(parent['terms'],size):
            X,w,e=refit(p,s,y,terms)
            J=[]
            for i,(c,b) in enumerate(terms):
                a=-w[i+2]*(1-X[:,i+2]**2)/b
                J.extend([a,a*(p-c)/b])
            J=np.column_stack(J)
            Q=np.linalg.qr(X)[0]
            step=np.linalg.lstsq(J-Q@(Q.T@J),e,rcond=1e-9)[0].reshape(-1,2)
            for factor in alpha*np.exp(rng.uniform(-.65,.35,6)):
                new=np.array(terms)+step*factor
                if np.any(new[:,1]<1e-5):continue
                _,coef,res=refit(p,s,y,new)
                choices.append((float(np.linalg.norm(res)),float(factor),dict(parent,terms=new.tolist(),weights=coef.tolist())))
    assert len(choices)>=6
    return sorted(choices,key=lambda a:a[0])[:6]

def checked(m,x):
    a,_,counts=integrate(m,x)
    if isinstance(m,list):return a,_,counts
    acc=abs(np.diff(a['v'],axis=1)*HZ)
    assert np.isfinite(acc+a['f']).all()
    return a,int(((acc>1e5)|(a['f']>1e6)).any(1).sum()),counts

def rig():
    spec=importlib.util.spec_from_file_location('rig',campaigns[5]/'holdout/plant.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def train():
    x,val=np.array(data['x']),np.array(data['validation'])
    policy=ask(x)
    trace=rig().trace
    ref=trace('psi',x,HZ);truth=trace('psi',val,HZ)
    p,s,y=[a.ravel()[::7] for a in (ref['q'][:,:-1],ref['v'][:,:-1],
         np.diff(ref['v'],axis=1)*HZ-original['beta']*ref['f'])]
    archive={};cost={};logs=[];deploy={}
    def trial(m):
        key=digest(m)
        a,n,_=checked(m,val)
        assert n==0
        cost[key]=float((scores(a,truth)/[.1,1.,1000.,1.,10.]).mean())
        archive[key]=m
        return key
    root=trial(original)
    parent=reset=deploy['prior']=root
    scale=1.
    for g in range(1,4):
        for arm in ('learn','cut','reset'):
            base=root if arm=='reset' else parent
            level=scale if arm=='learn' else 1.
            seed=19100+g+(100 if arm=='reset' else 0)
            proposals=rewrite(archive[base],p,s,y,level,np.random.default_rng(seed))
            trials=[dict(key=trial(m),factor=factor,residual=r)for r,factor,m in proposals]
            best=min(trials,key=lambda t:cost[t['key']])
            winner=min([reset if arm=='reset' else base,best['key']],key=cost.get)
            deploy[arm+str(g)]=winner
            logs.append(dict(arm=arm,g=g,seed=seed,scale=level,parent=base,trials=trials,selected=winner))
            if arm=='learn':
                nextscale=best['factor'] if winner!=base else scale*.5
            if arm=='reset':reset=winner
        scale=nextscale
        parent=deploy['learn'+str(g)]
    return dict(base=data['base'],deployed=deploy,programs=archive,cost=cost,runs=logs),policy

if __name__=='__main__':
    assert not (O/'lock.json').exists()
    start=time.monotonic()
    r,policy=train()
    write(O/'lock.json',dict(rows={'21':r},policy=policy,seconds=time.monotonic()-start,
        code=sha(P/'ask.py'),parent=sha(R/'lock.json')))
    print(read(O/'lock.json')['seconds'],[(k,policy['policies'][policy[k]],policy['values'][policy[k]])for k in ('active','prior','random')])
    for k,v in r['deployed'].items():print(k,r['cost'][v],len(r['programs'][v]['terms']))
