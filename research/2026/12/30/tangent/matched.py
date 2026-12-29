"""Observability check in disclosed development plants, independent of candidate fitting."""
from tangent import *
from itertools import product

def run(trace,task):
    steps=[100,180,300,480,900]
    settings=list(product([.8,1.,1.2],steps,['air','contact'],[.2,.9]))
    x=np.array([[m,1.,e] for m,step,kind,e in settings])
    times=np.array([s[1]for s in settings])
    goal=np.array([[-.01,-1.]if kind=='air' else [.01,1.] for m,t,kind,e in settings])
    original=trace(task,x,HZ)
    bank=trace.__globals__['_PLANTS']
    entry=bank[task];step=0
    def wrapped(q,v,*args):
        nonlocal step
        active=times==step
        q[active]=goal[active,0]
        v[active]=goal[active,1]
        step+=1
        return entry[1](q,v,*args)
    bank[task]=(entry[0],wrapped,*entry[2:])
    try:obs=trace(task,x,HZ)
    finally:bank[task]=entry
    i=np.arange(len(x))
    for k in ('q','v','f'):
        prefix0=np.arange(obs[k].shape[1])<times[:,None]
        assert np.array_equal(original[k][prefix0],obs[k][prefix0])
    assert np.array_equal(obs['q'][i,times],goal[:,0])
    assert np.array_equal(obs['v'][i,times],goal[:,1])
    a=HZ*(obs['v'][i,times+1]-goal[:,1])
    f=obs['f'][i,times]
    out=[]
    for k in range(0,len(x),2):
        mat,t,branch,_=settings[k]
        out.append(dict(material=mat,step=t,branch=branch,goal=goal[k].tolist(),excitation=x[k:k+2,2].tolist(),
              prior_peak=original['q'][k:k+2,:t].max(1).tolist(),acc=a[k:k+2].tolist(),force=f[k:k+2].tolist(),
              delta_acc=float(a[k+1]-a[k]),delta_force=float(f[k+1]-f[k])))
    return out

if __name__=='__main__':
    start=time.monotonic()
    rows={}
    for j,(r,x,q,trace,y) in enumerate(cases()):
        if j not in (12,21):continue
        task=r['task'];rows[task]=run(trace,task)
        for branch in ('air','contact'):
            vals=[abs(t['delta_acc'])for t in rows[task] if t['branch']==branch]
            forces=[abs(t['delta_force'])for t in rows[task] if t['branch']==branch]
            print(task,branch,sum(v>1e-8 for v in vals),max(vals),max(forces))
    write(ROOTDIR/'results/matched.json',dict(rows=rows,seconds=time.monotonic()-start,code=sha(ROOTDIR/'matched.py')))
