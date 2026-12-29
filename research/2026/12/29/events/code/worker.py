"""In a short-lived process, consume only support and the query coordinate array."""
import json,hashlib,sys
from invent import *
from metric import encode
import baseline

def worker(folder):
    load(folder/'dynamics.so')
    with np.load(folder/'support.npz')as f:
        x=f['x'];q=f['query'];state={k:f[k]for k in ('q','v','f')}
    methods,history=research(x,state)
    result={};computed={}
    for name in [*methods,'fixed','kernel']:
        key=digest(methods[name]) if name in methods else name
        if key in computed:
            result[name]=computed[key];continue
        if name in methods:
            a,bad,counts=rollout(methods[name],q)
        else:
            a=baseline.fit(x,state,q,name);bad=0;counts=[]
        obs=readout(a,4800)
        check=hashlib.sha256()
        for field in ('q','v','f'):check.update(np.ascontiguousarray(a[field],dtype='<f8').tobytes())
        computed[key]=result[name]=dict(obs=encode(obs),hash=check.hexdigest(),bad=bad,
             counts=counts,expression=key,ghost=int(((a['q'][:,:-1]<=0)&(a['f']>1.e-6)).any(1).sum()))
        if name in ('second','third','cut','kernel','start'):
            np.savez(folder/(name+'.npz'),**a)
    return dict(models=result,log=history)
if __name__=='__main__':
    f=Path(sys.argv[1])
    write(f/'receipt.json',worker(f))
