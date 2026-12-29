"""Predict prolonged paired responses from the first two echo ratios."""
from sweep import *

def identify(taps,rows):
    d,second=sorted(map(int,taps))
    assert second==2*d
    first=taps[str(d)]
    ratio=taps[str(second)]/first
    pair={r['gap']:r['df'] for r in rows if r['hz']==4800 and r['lag']==second}
    return d,first,ratio,ratio*pair[d]/pair[0]

def measure(task,trace,d,sets,factor):
    bank=trace.__globals__['_PLANTS']
    entry=bank[task]
    step=0
    k=9*d*factor
    def wrapped(q,v,*args):
        nonlocal step
        if step<=k:
            q[:]=.008
            v[:]=.7
            if (k-step)%(d*factor)==0:
                lag=(k-step)//(d*factor)
                for i,(n,mask,amp) in enumerate(sets):
                    if 0<lag<n and mask&(1<<(lag-1)):q[2*i:2*i+2]=-.001
                    if lag==n:v[2*i+1]+=amp
        step+=1
        return entry[1](q,v,*args)
    bank[task]=(entry[0],wrapped,*entry[2:])
    try:r=trace(task,np.tile([1.,1.,.3],(2*len(sets),1)),4800*factor)
    finally:bank[task]=entry
    assert np.all(r['q'][:,k]==.008) and np.all(r['v'][:,k]==.7)
    return r['f'][1::2,k]-r['f'][::2,k]

if __name__=='__main__':
    start=time.monotonic()
    src=out/'falsify.json'
    target=out/'echo.json'
    assert not target.exists()
    taps=read(out/'kernel.json')['rows']['21']['taps']
    d,first,on,off=identify(taps,read(src)['rows'])
    sets=[(n,m,a) for n in range(4,9) for m in range(2**(n-1)) for a in (-.42,.67)]
    predictions=[]
    for n,m,a in sets:
        gaps=bin(m).count('1')
        predictions.append([a*taps.get(str(n*d),0.),a*first*on**(n-1),
                            a*first*on**(n-1-gaps)*off**gaps])
    results={}
    for j,(row,train,q,trace,y) in enumerate(cases()):
        if j!=21:continue
        for factor in (1,2):
            df=measure(row['task'],trace,d,sets,factor)
            err=abs(df[:,None]-predictions)
            results[str(factor*4800)]=dict(df=df.tolist(),worst=err.max(0).tolist(),
                                           fails=(err>.01).sum(0).tolist())
    assert len(results)==2
    write(target,dict(rows=results,sets=sets,predictions=predictions,d=d,first=first,on=on,off=off,
                      seconds=time.monotonic()-start,parent=hashlib.sha256(src.read_bytes()).hexdigest()))
