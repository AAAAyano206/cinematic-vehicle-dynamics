"""Controlled memory probes. Prescribed states, not reachable trajectories."""
from recall import cases, ROOTDIR, read, write, np
import time, sys, hashlib

out=ROOTDIR/'results'
def probe(trace,task,sets,factor):
    bank=trace.__globals__['_PLANTS']
    entry=bank[task]
    k=192*factor
    changes={}
    for i,(_,pulse) in enumerate(sets):
        for lag,amp in pulse:
            changes.setdefault(k-lag*factor,[]).append((i,amp))
    step=0
    def wrapped(q,v,*args):
        nonlocal step
        if step<=k:
            q[:]=[p for p,_ in sets] if step==10*factor else .008
            v[:]=.7
            for i,a in changes.get(step,[]):v[i]+=a
        step+=1
        return entry[1](q,v,*args)
    bank[task]=(entry[0],wrapped,*entry[2:])
    try:r=trace(task,np.tile([1.,1.,.3],(len(sets),1)),4800*factor)
    finally:bank[task]=entry
    assert np.all(r['q'][:,k]==.008) and np.all(r['v'][:,k]==.7)
    f=r['f'][:,k]
    a=r['v'][:,k+1]*4800*factor
    return f-f[0],a-a[0]

def fit(trace,task,beta):
    peaks=np.linspace(.008,.05,22).tolist()
    sets=[(p,[]) for p in peaks]+[(.008,[(i,.5)]) for i in range(1,145)]
    df,da=probe(trace,task,sets,1)
    table=df[:len(peaks)]
    taps={str(i):float(v*2) for i,v in enumerate(df[len(peaks):],1) if abs(v)>.01}
    return dict(task=task,peak=peaks,table=table.tolist(),enabled=bool(max(abs(table))>.01),
                taps=taps,beta=beta,fit=df.tolist(),acc=da.tolist())

def test(trace,task,r):
    taps=r['taps']
    modes=sorted(set([1,72,144]+[int(l)+j for l in taps for j in (-1,0,1)]))
    sets=[(.008,[])]
    for p in [.015,.023,.037,.045]:
        for lag in modes:
            for amp in [-.3,.8]:sets.append((p,[(lag,amp)]))
        sets.append((p,[(i,.35 if n%2 else -.25) for n,i in enumerate(modes)]))
    peak=np.interp([p for p,_ in sets],r['peak'],r['table'])*r['enabled']
    total=peak+np.array([sum(taps.get(str(i),0)*v for i,v in pulses) for _,pulses in sets])
    rows={}
    for factor in (1,2):
        f,a=probe(trace,task,sets,factor)
        def mae(v):return float(np.mean(abs(v[1:])))
        rows[str(factor*4800)]=dict(f=f.tolist(),a=a.tolist(),zero=mae(f),peak=mae(f-peak),
            full=mae(f-total),acc=mae(a-total*r['beta']),worst=float(max(abs(f-total))))
    return dict(sets=sets,pred=total.tolist(),rows=rows)

if __name__=='__main__':
    start=time.monotonic()
    blind=sys.argv[1:]==['--test']
    src=out/('kernel.json' if blind else 'lock.json')
    dest=out/('sweep.json' if blind else 'kernel.json')
    assert not dest.exists()
    data=read(src)['rows']
    rows={}
    for j,(row,train,q,trace,y) in enumerate(cases()):
        if j not in (12,21):continue
        r=data[str(j)]
        rows[str(j)]=test(trace,row['task'],r) if blind else fit(trace,row['task'],r['beta'])
    assert len(rows)==2
    write(dest,dict(rows=rows,seconds=time.monotonic()-start,parent=hashlib.sha256(src.read_bytes()).hexdigest()))
