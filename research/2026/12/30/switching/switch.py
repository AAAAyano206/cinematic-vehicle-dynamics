from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'2026-12-30-recall'))
from recall import *
from echo import identify
D=Path(__file__).resolve().parent
R=D/'results'
prior=ROOTDIR/'results'
old=rollout

def intervene(trace,task,d):
    # Keep both histories identical except for one early velocity pulse.
    bank=trace.__globals__['_PLANTS']
    entry=bank[task]
    step=0
    speeds=np.repeat([.7,-1.,-3.,-5.,-7.,-9.,-12.],2)
    def wrapped(q,v,*args):
        nonlocal step
        q[:]=.008
        v[:]=.7
        if step==d:v[1::2]+=.6
        if step==2*d:v[:]=speeds
        step+=1
        return entry[1](q,v,*args)
    bank[task]=(entry[0],wrapped,*entry[2:])
    try:f=trace(task,np.tile([1.,1.,.3],(len(speeds),1)),HZ)['f']
    finally:bank[task]=entry
    resp=f[1::2,3*d]-f[::2,3*d]
    stable=(f[1::2,2*d]>0)==(f[::2,2*d]>0)
    signed=resp*resp[0]>0
    bearing=f[::2,2*d]>0
    return dict(speeds=speeds[::2].tolist(),mid=f[:,2*d].tolist(),delta=resp.tolist(),
                stable=stable.tolist(),gate='force' if np.any(stable&~signed) and
                np.all(signed[stable]==bearing[stable]) else 'geometry')

def integrate(m,x,hz=HZ):
    if isinstance(m,list):return old(m,x)
    steps=round(.32*hz)
    q=np.zeros((len(x),steps+1));v=np.zeros_like(q);v[:,0]=10*x[:,2]
    f=np.empty((len(x),steps))
    mem=np.zeros((m['d']*hz//HZ,len(x)))
    a,b=x[:,:2].T
    c,e,h,g=m['force']
    w=m['weights']
    for k in range(steps):
        p=q[:,k];s=v[:,k];z=mem[k%len(mem)]
        force=np.where(p>0,np.maximum(0,a*p*(c+e*p)+b*(h*s+g*z)),0.)
        f[:,k]=force
        active=force>0 if m['gate']=='force' else p>0
        if m['gate']!='none':z[:]=np.where(active,s+m['on']*z,m['off']*z)
        acc=w[0]+w[1]*s+m['beta']*force
        for (center,scale),coef in zip(m['terms'],w[2:]):
            acc+=coef*np.tanh((p-center)/scale)
        v[:,k+1]=s+acc/hz
        q[:,k+1]=p+v[:,k+1]/hz
    assert np.isfinite(q).all() and np.isfinite(v).all()
    return dict(q=q,v=v,f=f),0,[]

def construct(x,ref,trace,task):
    taps=read(prior/'kernel.json')['rows']['21']['taps']
    d,first,on,off=identify(taps,read(prior/'falsify.json')['rows'])
    event=intervene(trace,task,d)
    f=ref['f'];p=ref['q'][:,:-1];s=ref['v'][:,:-1]
    z=np.zeros_like(f)
    for k in range(f.shape[1]-d):
        gate=f[:,k]>0 if event['gate']=='force' else p[:,k]>0
        z[:,k+d]=np.where(gate,s[:,k]+on*z[:,k],off*z[:,k])
    a,b=x[:,0,None],x[:,1,None]
    mask=f>0
    X=np.column_stack([col[mask] for col in (a*p,a*p*p,b*s,b*z)])
    force=np.linalg.lstsq(X,f[mask],rcond=None)[0]
    beta=read(prior/'kernel.json')['rows']['21']['beta']
    return dict(d=d,on=on,off=off,gate=event['gate'],force=force.tolist(),beta=beta,terms=[]),event

def propose(parent,p,s,target,level):
    features=[np.ones_like(p),s]+[np.tanh((p-c)/w) for c,w in parent['terms']]
    X=np.column_stack(features)
    # Project away parent span before ranking additions.
    Q=np.linalg.qr(X)[0]
    resid=target-Q@(Q.T@target)
    lo,hi=np.percentile(p,[1,99])
    if level and parent['terms']:
        center,width=parent['terms'][-1]
        centers=center+np.linspace(-2,2,11)*width/level
        widths=width*np.exp(np.linspace(-1,1,7)/level)
    else:
        centers=np.linspace(lo,hi,21)
        widths=(hi-lo)*np.geomspace(.01,.4,7)
    ranked=[]
    for c in centers:
        for w in widths:
            feature=np.tanh((p-c)/w)
            rem=feature-Q@(Q.T@feature)
            norm=np.linalg.norm(rem)
            if norm>1e-6:ranked.append((abs(rem@resid)/norm,float(c),float(w)))
    for score,c,w in sorted(ranked,reverse=True)[:6]:
        A=np.column_stack([X,np.tanh((p-c)/w)])
        weights=np.linalg.lstsq(A,target,rcond=None)[0]
        yield dict(parent,terms=parent['terms']+[[c,w]],weights=weights.tolist()),float(score)

def train():
    data=read(F/'results/lock.json')['rows']['21']
    x,val=np.array(data['x']),np.array(data['validation'])
    spec=importlib.util.spec_from_file_location('rig',campaigns[5]/'holdout/plant.py')
    rig=importlib.util.module_from_spec(spec);spec.loader.exec_module(rig)
    task='psi'
    ref=rig.trace(task,x,HZ);truth=rig.trace(task,val,HZ)
    root,event=construct(x,ref,rig.trace,task)
    p,s,t=[a.ravel()[::7] for a in (ref['q'][:,:-1],ref['v'][:,:-1],
         np.diff(ref['v'],axis=1)*HZ-root['beta']*ref['f'])]
    models0={};deploy={};logs=[]
    parent=root
    def cost(m):
        e=scores(integrate(m,val)[0],truth)
        return float((e/[.1,1.,1000.,1.,10.]).mean())
    for gen in range(1,4):
        current=parent
        for name in ['learn','cut','reset']:
            base=root if name=='reset' else current
            trials=[]
            for m,gain in propose(base,p,s,t,gen-1 if name=='learn' else 0):
                key=digest(m);models0[key]=m
                trials.append(dict(key=key,gain=gain,cost=cost(m)))
            assert len(trials)==6
            best=min(trials,key=lambda r:r['cost'])
            key=digest(base) if base['terms'] and cost(base)<=best['cost'] else best['key']
            deploy[name+str(gen)]=key
            logs.append(dict(arm=name,gen=gen,parent=digest(base),trials=trials,selected=key))
            if name=='learn':parent=models0[key]
    for gate in ('none','geometry'):
        m=dict(parent,gate=gate);models0[digest(m)]=m;deploy[gate]=digest(m)
    return dict(base=data['base'],event=event,root=root,deployed=deploy,programs=models0,runs=logs)

if __name__=='__main__':
    assert not (R/'lock.json').exists()
    start=time.monotonic()
    r=train()
    write(R/'lock.json',dict(rows={'21':r},seconds=time.monotonic()-start,code=sha(D/'switch.py')))
    print(r['root'],r['event'])
    for a in r['runs']:print(a['arm'],a['gen'],min(b['cost'] for b in a['trials']),a['selected'][:6])
