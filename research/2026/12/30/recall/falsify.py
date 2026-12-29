"""Paired finite-window falsification. Keep the same gap in both histories."""
from sweep import *

def gap_probe(trace,task,lag,gap,factor):
    bank=trace.__globals__['_PLANTS']
    entry=bank[task]
    step=0
    def changed(q,v,*args):
        nonlocal step
        if gap and step==(192-gap)*factor:q[:]=-.001
        step+=1
        return entry[1](q,v,*args)
    bank[task]=(entry[0],changed,*entry[2:])
    try:
        return probe(trace,task,[(.008,[]),(.008,[(lag,.6)])],factor)
    finally:bank[task]=entry

if __name__=='__main__':
    start=time.monotonic()
    src=out/'kernel.json'
    target=out/'falsify.json'
    assert not target.exists()
    rows=[]
    for j,(row,train,q,trace,y) in enumerate(cases()):
        if j!=21:continue
        taps=read(src)['rows'][str(j)]['taps']
        d=min(map(int,taps))
        for factor in (1,2):
            for gap in (0,d):
                for lag in [2*d,3*d-1,3*d,3*d+1]:
                    f,a=gap_probe(trace,row['task'],lag,gap,factor)
                    pred=.6*taps.get(str(lag),0.)
                    rows.append(dict(hz=4800*factor,gap=gap,lag=lag,pred=pred,df=float(f[1]),
                                     da=float(a[1]),error=float(abs(f[1]-pred))))
    assert len(rows)==16
    write(target,dict(rows=rows,seconds=time.monotonic()-start,parent=hashlib.sha256(src.read_bytes()).hexdigest()))
