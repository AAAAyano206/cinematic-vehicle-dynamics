"""Hardware experiment: predict local response on GPU, integrate six real trajectories per arm."""
from dynamics import vector,fromvector,jet,scores
import sys,json,hashlib,time
import numpy as np
import torch as t
from pathlib import Path
def digest(a):
    return hashlib.sha256(json.dumps(a,sort_keys=True,allow_nan=False).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
units=np.array([.1,1.,1000.,1.,10.])
scale=np.array([30.,1.,40.,.05,.02])
def propose(m,a,J,ref,prior,sample,learn,seed):
    # Choose trajectory subsets using previous residuals separately from the search prior.
    rng=np.random.default_rng(seed)
    uniform=rng.random(24)
    if prior and sample:uniform+=np.array(prior['hardness'])
    chosen=np.argsort(-uniform)[:12]
    blocks=[]
    for k,u in zip(('q','v','f'),units):
        h=np.concatenate((J[k]*scale,(a[k]-ref[k])[:,:,None]),axis=2)/u
        blocks.append(h.transpose(0,2,1)@h/h.shape[1])
    blocks=np.stack(blocks,1)
    normal=blocks[chosen].mean((0,1))
    direction=np.linalg.lstsq(normal[:5,:5],-normal[:5,5],rcond=1e-12)[0]
    # Inherit an empirical trust scale. Same perturbation matrix in each paired arm.
    old=prior['gain'] if learn and prior else 1.
    t.manual_seed(seed)
    dtype=t.float64
    noise=t.randn((65536,5),dtype=dtype,device='cuda')
    delta=t.tensor(direction,device='cuda')*(1+noise*.18)*old
    delta[0]=t.tensor(direction,device='cuda')
    z=t.cat((delta,t.ones((len(delta),1),device='cuda',dtype=dtype)),1)
    A=t.as_tensor(blocks,device='cuda')
    energy=((z[:,:,None]*z[:,None,:]).reshape(-1,36)@A.reshape(-1,36).T).clamp_min(0)
    y=energy.sqrt().reshape(-1,len(blocks),3)
    base=A[:,:,5,5].sqrt()
    bad=(y>base).any(2).sum(1)
    priority=bad*1.e5+y.mean((1,2))+y.mean(2).amax(1)*.1
    priority[delta[:,4]*scale[4]+vector(m)[4]<=0]=t.inf
    ix=priority.argsort(stable=True)[:5]
    return delta[ix].cpu().numpy(),chosen.tolist(),old
def run(seed):
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    st=time.monotonic()
    bank=np.load('dev.npz')
    x=bank['x'];base=json.loads(Path('base.json').read_text())
    root=digest(base)
    archive={root:base};deployed={'start':root};history=None;logs=[]
    for i in (1,2,3):
        parent=root if i==1 else deployed['full'+str(i-1)]
        for arm in ('full','noquery','nofit','double','local','reset'):
            anchor=root if arm=='reset' else deployed['local'+str(i-1)] if arm=='local' and i>1 else parent
            m=archive[anchor];a,J=jet(m,x)
            old=scores(a,bank)
            trials,chosen,factor=propose(m,a,J,bank,history,arm in ('full','nofit'),arm in ('full','noquery'),seed+1000*i)
            before=cost=float((old/units).mean())
            win=anchor;best=old;changes=[];gain=1.
            for step in trials:
                child=fromvector(m,vector(m)+step*scale)
                u,_=jet(child,x)
                err=scores(u,bank)
                assert np.isfinite(err).all()
                rows=np.flatnonzero((err>old).any(1)).tolist()
                bad=int(((abs(np.diff(u['v'],axis=1)*4800)>1e5)|(u['f']>1e6)).any(1).sum())
                value=float((err/units).mean())
                changes.append(dict(model=child,harmed=rows,cost=value,bad=bad))
                if not rows and not bad and value<cost:
                    win=digest(child);archive[win]=child;cost=value;best=err
                    gain=float(np.clip(1-cost/max(before,1.e-25),.2,1))
            key=arm+str(i)
            deployed[key]=win
            if arm=='full':
                hardness=(best/units).mean(1)
                update=dict(gain=gain,hardness=(hardness/max(hardness.max(),1e-18)).tolist())
            logs.append(dict(key=key,parent=anchor,chosen=chosen,factor=factor,cost=cost,trials=changes))
        history=update
    return dict(seed=seed,programs=archive,deployed=deployed,logs=logs,seconds=time.monotonic()-st,
        code=sha(__file__),input_hashes={p:sha(p)for p in ('dev.npz','base.json','dynamics.py')},
        device=t.cuda.get_device_name(),torch=t.__version__,numpy=np.__version__)
if __name__=='__main__':print(json.dumps(run(int(sys.argv[1])),allow_nan=False))
