import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]/'2026-12-29-events/code'))
import state as discover
from common import *
from runtime import load,rollout
import baseline
from metric import readout,encode
import hashlib

def worker(folder):
    load(folder/'dynamics.so')
    with np.load(folder/'support.npz')as f:
        x=f['x'];q=f['query'];state={k:f[k]for k in ('q','v','f')}
    probes=read(folder/'probe.json')
    methods,history=discover.research(x,state,probes['active']['modes'])
    for label,modes in [('amplitude',probes['amplitude']['modes']),('disagree',probes['disagree']['modes']),('distance',probes['distance']['modes']),('random',probes['random']['modes']),('passive',[])]:
        alt,log=discover.research(x,state,modes,True)
        for g in ('first','second','third'):methods[label+g]=alt[g]
        history[label]=log
    history['observations']=probes
    result={}
    for name in [*methods,'fixed','kernel']:
        key=digest(methods[name]) if name in methods else name
        if name in methods:
            a,bad,counts=rollout(methods[name],q)
        else:
            a=baseline.fit(x,state,q,name);bad=0;counts=[]
        obs=readout(a,4800)
        check=hashlib.sha256()
        for field in ('q','v','f'):check.update(np.ascontiguousarray(a[field],dtype='<f8').tobytes())
        result[name]=dict(obs=encode(obs),hash=check.hexdigest(),bad=bad,
             counts=counts,expression=key,ghost=int(((a['q'][:,:-1]<=0)&(a['f']>1.e-6)).any(1).sum()))
        if name in ('second','third','cut','kernel','start'):
            np.savez(folder/(name+'.npz'),**a)
    return dict(models=result,log=history)
if __name__=='__main__':
    f=Path(sys.argv[1])
    write(f/'receipt.json',worker(f))
