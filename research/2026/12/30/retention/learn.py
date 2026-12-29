from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'2026-12-30-interrogate'))
from ask import *
HERE0=Path(__file__).resolve().parent
OUT=HERE0/'results'
src=prior/'kernel.json'
rows0=read(src)['rows']
key,= [k for k,v in rows0.items() if max(map(abs,v['table']))>.01 and not v['taps']]
task=rows0[key]['task']
flight=read(F/'results/lock.json')['rows'][key]
frozen=read(O/'short.json')['rows']['21']

def plant():
    spec=importlib.util.spec_from_file_location('bench',campaigns[int(key)//4]/'holdout/plant.py')
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)
    return lib

def form(m,z):
    u=np.maximum(z-m['threshold'],0.)
    b,c=m['params']
    if m['mode']=='inverse':return u/(b+c*u)
    if m['mode']=='log':return b*u**c
    return b*u+c*u*u

def discover():
    z=np.array(rows0[key]['peak']);y=np.array(rows0[key]['table'])
    first=np.flatnonzero(abs(y)>.01)[0]
    assert first>=1 and max(abs(y[:first]))<=.01
    threshold=z[first-1];x=z[first:]-threshold;d=y[first:]
    opts=[]
    for mode,X,t in [('direct',[x,x*x],d),('inverse',[np.ones_like(x),x],x/d),
                     ('log',[np.ones_like(x),np.log(x)],np.log(abs(d)))]:
        b,c=np.linalg.lstsq(np.column_stack(X),t,rcond=None)[0]
        if mode=='log':b=np.sign(d[0])*np.exp(b)
        m=dict(mode=mode,params=[float(b),float(c)],threshold=float(threshold))
        opts.append(dict(m,error=float(np.linalg.norm(form(m,z)-y))))
    return sorted(opts,key=lambda m:m['error'])

def schedules(opts):
    # Disjoint strata, one query per bin. No access to the response.
    grid=np.linspace(.01411,.05411,240,endpoint=False).reshape(12,-1)
    gap=abs(form(opts[0],grid)-form(opts[1],grid))
    rand=np.random.default_rng(2166)
    chosen=np.column_stack([gap.argmax(1),np.full(12,10),rand.integers(0,20,12)])
    rows=grid[np.arange(12)[:,None],chosen]
    assert not set(rows.ravel())&set(rows0[key]['peak'])
    return rows.tolist()

def roll(m,x,hz=HZ):
    if isinstance(m,list) or 'curve' not in m:return checked(m,x)
    steps=round(.32*hz)
    q=np.zeros((len(x),steps+1));v=np.zeros_like(q);v[:,0]=10*x[:,2]
    f=np.zeros((len(x),steps));peak=np.zeros(len(x));bad=np.zeros(len(x),bool)
    a,b=x[:,:2].T
    c,d,e,g=m['force'];powers=m['powers'];weights=m['weights']
    for k in range(steps):
        p=q[:,k];s=v[:,k]
        if m['gate']=='reset':peak[p<=0]=0
        peak=np.maximum(peak,p)
        state=p if m['gate']=='instant' else peak
        f[:,k]=np.where(p>0,np.maximum(0,a*p*(c+d*p+g*form(m['curve'],state))+e*b*s),0.)
        acc=m['beta']*f[:,k]
        for power,w in zip(powers,weights):acc+=w*np.sin(p*power)
        bad|=(abs(acc)>1e5)|(f[:,k]>1e6)
        v[:,k+1]=s+acc/hz
        q[:,k+1]=p+v[:,k+1]/hz
    assert np.isfinite(v).all() and np.isfinite(f).all()
    return dict(q=q,v=v,f=f),int(sum(bad)),[]

def build(x,a,curve):
    p=a['q'][:,:-1];s=a['v'][:,:-1];f=a['f'];use=f>0
    b=x[:,0,None]*p
    X=np.column_stack([v[use] for v in (b,b*p,x[:,1,None]*s,b*form(curve,np.maximum.accumulate(p,1)))])
    coef=np.linalg.lstsq(X,f[use],rcond=None)[0]
    beta=rows0[key]['beta']
    y=np.diff(a['v'],axis=1)*HZ-beta*f
    return dict(curve=curve,force=coef.tolist(),beta=beta,gate='full'),p.ravel()[::9],y.ravel()[::9]

def proposal(parent,p,y,increment,seed):
    old=parent['powers']
    X=np.sin(p[:,None]*old)
    Q=np.linalg.qr(X)[0]
    residual=y-Q@(Q.T@y)
    rng=np.random.default_rng(seed)
    # Width estimated from the explored positions. Inheritance shifts the next band.
    width=np.pi/np.ptp(p)
    center=old[-1]+increment
    ranked=[]
    for k in abs(center+width*rng.uniform(-2.,2.,48)):
        z=np.sin(p*k)
        rem=z-Q@(Q.T@z)
        if np.linalg.norm(rem)<1e-8:continue
        coef=np.linalg.lstsq(np.column_stack([X,z]),y,rcond=None)[0]
        rank=abs(rem@residual)/np.linalg.norm(rem)
        ranked.append((float(rank),dict(parent,powers=old+[float(k)],weights=coef.tolist())))
    assert len(ranked)>=6
    return sorted(ranked,key=lambda t:-t[0])[:6]

def train():
    opts=discover()
    x,val=np.array(flight['x']),np.array(flight['validation'])
    trace=plant().trace
    base,p,y=build(x,trace(task,x,HZ),opts[0])
    truth=trace(task,val,HZ)
    w=np.pi/np.ptp(p)
    z=np.sin(p*w)
    first=dict(base,powers=[float(w)],weights=[float(z@y/(z@z))])
    costs={};programs={};logs=[];deploy={}
    def trial(m):
        h=digest(m);programs[h]=m
        a,bad,_=roll(m,val)
        costs[h]=float((scores(a,truth)/[.1,1.,1000.,1.,10.]).mean())+bad*1e6
        return h
    root=parent=reset=deploy['prior']=trial(first)
    inc=0.
    for gen in range(1,4):
        for arm in ('learn','cut','reset'):
            start=root if arm=='reset' else parent
            shift=inc if arm=='learn' else 0.
            seed=66000+gen+100*(arm=='reset')
            tries=[dict(rank=r,k=trial(m))for r,m in proposal(programs[start],p,y,shift,seed)]
            chosen=min([reset if arm=='reset' else start]+[t['k'] for t in tries],key=costs.get)
            deploy[arm+str(gen)]=chosen
            logs.append(dict(gen=gen,arm=arm,parent=start,shift=shift,seed=seed,trials=tries,winner=chosen))
            if arm=='reset':reset=chosen
        prev=parent;parent=deploy['learn'+str(gen)]
        inc=programs[parent]['powers'][-1]-programs[prev]['powers'][-1] if parent!=prev else -inc*.5
    for gate in ('reset','instant'):
        m=dict(programs[parent],gate=gate)
        programs[digest(m)]=m;deploy[gate]=digest(m)
    return dict(base=flight['base'],programs=programs,deployed=deploy,cost=costs,runs=logs),opts,schedules(opts)

if __name__=='__main__':
    assert not (OUT/'lock.json').exists()
    start=time.monotonic()
    record,opts,policy=train()
    fixed=frozen['deployed']['learn3']
    oldrow=dict(base=frozen['base'],programs={fixed:frozen['programs'][fixed]},
                deployed={a:fixed for a in record['deployed']})
    write(OUT/'lock.json',dict(rows={key:record,'21':oldrow},curves=opts,policy=policy,
        parent=sha(src),frozen=sha(O/'short.json'),code=sha(HERE0/'learn.py'),seconds=time.monotonic()-start))
    print(read(OUT/'lock.json')['seconds'],key,opts,record['programs'][record['deployed']['prior']]['force'])
    print([(a,record['cost'].get(k)) for a,k in record['deployed'].items()])
