"""Counterfactual replay of frozen equations with the initial parent velocity restored."""
from check import *
import check
import runtime

def compile_replay(tmp):
    global fn
    raw=(V/'runner.cpp').read_text()
    src=raw.replace('int *counts){','int *counts,const double *first,const double *pulse){')
    src=src.replace('vel+=dt*acc;pos+=dt*vel;', '''vel+=dt*acc;
   if(k==0)vel=first[i];
   if(k==pulse[2*i])vel+=pulse[2*i+1];
   pos+=dt*vel;''')
    cpp=tmp/'replay.cpp';cpp.write_text(src)
    so=tmp/'replay.so'
    subprocess.run(['c++','-std=c++17','-ffp-contract=off','-O3','-fPIC','-shared',str(cpp),'-o',str(so)],check=True)
    fn=ct.CDLL(str(so)).integrate
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*9;fn.restype=ct.c_int

def replay(p,x,first,pulses=None):
    x=np.ascontiguousarray(x,float)
    first=np.ascontiguousarray(first,float)
    pulses=np.ascontiguousarray(pulses,float) if pulses is not None else np.full((len(x),2),-1.)
    assert first.shape==(len(x),) and pulses.shape==(len(x),2)
    tab,size=runtime.pack(p)
    q=np.empty((len(x),1537));v=np.empty_like(q);f=np.empty((len(x),1536))
    counts=np.zeros((len(x),4),np.int32)
    bad=fn(len(x),*[a.ctypes.data for a in (x,tab,size,q,v,f,counts,first,pulses)])
    assert bad>=0
    return dict(q=q,v=v,f=f),bad,counts.sum(0).tolist()

def prefix(base,alt):
    hit=np.maximum.accumulate(base['q']>0,1)&(base['q']<=0)
    mask=~np.maximum.accumulate(hit,1)
    mask[:,1:]|=mask[:,:-1].copy()
    for k in ('q','v','f'):
        use=mask if k!='f' else mask[:,1:]
        assert np.array_equal(base[k][use],alt[k][use])
    return int(mask.sum())

def fixed(lock):
    cache={};aliases={};checks=[]
    for r in lock.values():
        for k in r['programs']:aliases[k]=r['base']
    def apply(p,x):
        key=digest(p)
        if key not in aliases:return rollout(p,x)
        ref=cache[(aliases[key],digest(x.tolist()))]
        a,b,c=replay(p,x,ref['v'][:,1])
        checks.append(prefix(ref,a))
        if key==aliases[key]:assert checksum(a)==checksum(ref)
        return a,b,c
    # Keep only per-package baselines in memory.
    for j,(row,training,q,*_) in enumerate(cases()):
        if str(j) in lock:
            grid,pair=models(j,row,training)
            for x in (q,grid):
                cache[(digest(pair[0]),digest(x.tolist()))]=rollout(pair[0],x)[0]
    def trial(p,x):
        a,b,_=apply(p,x)
        return a,(abs(a['v'])/(1+10*x[:,2,None])).max(1),b
    check.rollout=apply;check.test=trial
    return evaluate(lock),checks

def pulsecheck(lock):
    result={}
    for j,(row,train0,q,trace,y) in enumerate(cases()):
        if str(j)not in lock:continue
        r=lock[str(j)];base=models(j,row,train0)[1][0]
        info=r['intervention']
        x=np.array(r['x'])[info['idx']]
        steps=np.array(info['steps'])
        first=rollout(base,x)[0]['v'][:,1]
        kicks=[np.column_stack([steps,np.full(len(x),a)])for a in (-.5,.5)]
        refs=[trace(row['task'],x,HZ,k)for k in kicks]
        model={'start':base}
        for tag in ('full','static','plain'):
            model[tag]=unpack(r['programs'][r['deployed'][tag+'learn3']])
        curves={}
        for k,p in model.items():
            pair=[replay(p,x,first,u)for u in kicks]
            assert all(b==0 for _,b,_ in pair)
            curves[k]=[a for a,b,c in pair]
        def stats(pair,i,t,e):
            neg,pos=[a['v'][i,t:e+1]for a in pair]
            acc=np.diff(pos-neg)*HZ
            work=.5*((pos[-1]**2-pos[0]**2)-(neg[-1]**2-neg[0]**2))
            return acc,pos-neg,work
        items=[]
        for i,k in enumerate(steps):
            t=k+1
            # Exclude kick and stop at first geometric return in any compared branch.
            shared=np.logical_and.reduce([a['q'][i,t:t+96]<=0 for pair in [refs,*curves.values()]for a in pair])
            n=int(np.cumprod(shared).sum())
            item=dict(index=i,steps=n)
            if n>=2:
                a,v,w=stats(refs,i,t,t+n-1)
                for name,curve in curves.items():
                    b,u,z=stats(curve,i,t,t+n-1)
                    informative=abs(a)>1e-8
                    item[name]=dict(acc=float(np.sqrt(np.mean((a-b)**2))),velocity=float(np.sqrt(np.mean((v-u)**2))),
                         work=float(abs(z-w)),wrong=int(sum(np.sign(a[informative])!=np.sign(b[informative]))),
                         count=int(sum(informative)),lag_ms=float(abs(abs(a).argmax()-abs(b).argmax())*1000/HZ)if informative.any() else None)
            items.append(item)
        result[str(j)]=items
    return result

if __name__=='__main__':
    start=time.monotonic()
    file=F/'results/lock.json';lock=read(file)['rows']
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp));compile_replay(Path(tmp))
        rows,counts=fixed(lock)
        pulse=pulsecheck(lock)
        write(F/'results/replay.json',dict(rows=rows,prefixes=counts,pulse=pulse,seconds=time.monotonic()-start,lock=sha(file)))
        summarize(rows)
