"""Shared replay for the six previously disclosed campaigns."""
import sys,tempfile,hashlib,importlib.util,copy,time
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
E=R/'2026-12-29-events'
V=R/'2026-12-29-rival'
sys.path[:0]=[str(V),str(E/'code')]
from runtime import *
import invent
from metric import readout,decode,encode,signature
from judge import measures,improves
campaigns=[E,E/'extension',E/'latent',R/'2026-12-29-probe',R/'2026-12-29-adapt',V]
def cases():
    for j,d in enumerate(campaigns):
        mod=importlib.util.spec_from_file_location('rig',d/'holdout'/(['novel.py','rig.py']+4*['plant.py'])[j])
        rig=importlib.util.module_from_spec(mod);mod.loader.exec_module(rig)
        path=d/'results/predictions.json'
        p=read(path);y=read(d/'results/truth.json')
        assert sha(path)==y['lock']
        for l,(row,seed) in enumerate(zip(p['rows'],[s for n in p['seeds']for s in np.random.SeedSequence(n).spawn(2)])):
            x,pool,q=inputs(seed);xx=np.vstack([x,pool[:24]])
            assert row['coordinates']==digest([xx.tolist(),q.tolist()])
            yield row,xx,q,rig.trace,decode(y['y'][l])
def restore(t):
    return t if type(t)==int else (t[0],restore(t[1]),restore(t[2]),t[3])
def program(row,g):
    p=copy.deepcopy(row['log'][g]['guarded'])
    for r in p:
        r['terms']=list(map(restore,r['terms']))
        r['memory']=[(a,b,c,[0.,0.,0.])if len(m)==3 else m for m in r.get('memory',[])for a,b,c in [m[:3]]]
    return p
def measure(p,q,ref,y,old=None):
    a,bad,_=rollout(p,q)
    h=hashlib.sha256()
    for k in ('q','v','f'):h.update(np.ascontiguousarray(a[k],dtype='<f8').tobytes())
    if old:assert h.hexdigest()==old['hash']
    u=a['v'];v=ref['v']
    err=np.stack([np.sqrt(np.mean((a['q']-ref['q'])**2,1)),np.sqrt(np.mean((u-v)**2,1)),
                  np.max(abs(u),1),np.sign(u[:,-1])!=np.sign(v[:,-1]),np.mean(abs(u*u-v*v)*.5,1)],1)
    pred=readout(a,4800)
    table=measures(pred.reshape(2,64,7).repeat(2,0),y)[0]
    return dict(hash=h.hexdigest(),bad=bad,errors=err.tolist(),table=table)
def replay():
    rows=[]
    for j,(row,x,q,trace,y)in enumerate(cases()):
        ref=trace(row['task'],q,4800)
        assert np.allclose(readout(ref,4800),y[::2].reshape(128,7),equal_nan=True)
        result=dict(task=row['task'])
        for g in ('first','third'):
            result[g]=measure(program(row,g),q,ref,y,row['models'][g])
        rows.append(result)
        print(j,row['task'],result['first']['bad'],result['third']['bad'],flush=True)
    return rows
def execute(fn,key):
    start=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        path=Path(tmp)/'native.so';build(path);load(path)
        values=fn()
        write(D/'results'/(key+'.json'),dict(rows=values,seconds=time.monotonic()-start))
if __name__=='__main__':execute(replay,'replay')
