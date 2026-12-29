from pathlib import Path
import sys
F=Path(__file__).resolve().parent
sys.path.insert(0,str(F.parent/'2026-12-30-separate'))
from score import *
HZ=4800
# Observe exponential traces of past speed, contact membership and compression.
MEM=[(1,.01,0,[0.,0.,0.]),(6,.005,0,[0.,0.,0.]),(2,.03,0,[0.,0.,0.])]

def pulses(trace,task,base,x,ref):
    pilot=rollout(base,x)[0]
    v=ref['v'][:,:-1];q=ref['q'][:,:-1]
    valid=(q<0)&(v<0)&(np.arange(1536)<1440)
    idx=np.flatnonzero(valid.any(1))
    err=np.abs(pilot['v'][:,:-1]-v)
    k=np.where(valid,err,-1).argmax(1)[idx]
    h=np.arange(len(idx))
    trajectories=[]
    for amount in [-.5,.5]:
        kick=np.column_stack([k,np.full(len(k),amount)])
        a=trace(task,x[idx],HZ,kick)
        assert np.array_equal(a['v'][h,k],ref['v'][idx,k])
        assert np.allclose(a['v'][h,k+1],ref['v'][idx,k+1]+amount)
        trajectories.append(a)
    minus,plus=trajectories
    sens=(plus['v']-minus['v'])[h[:,None],k[:,None]+[1,24,48,96]]
    return dict(idx=idx.tolist(),steps=k.tolist(),velocity_response=sens.tolist()),trajectories

def dataset(x,a,ids=None,steps=None,amount=0.):
    q,v,f=a['q'][:,:-1],a['v'][:,:-1],a['f']
    y=np.diff(a['v'],axis=1)
    if steps is not None:y[np.arange(len(x)),steps]-=amount
    X=[np.ones_like(q),q/.1,v*.1,x[:,0,None]-1,x[:,1,None]-1,x[:,2,None],np.arange(1536)/1536,
       np.maximum.accumulate(q,1)/.1,(np.cumsum(f,1)-f)/480000,np.column_stack([np.zeros(len(x)),f[:,:-1]])/10000]
    for signal,(_,r,_,_) in zip((v*.1,q>0,np.maximum(q/.1,0)),MEM):
        h=np.zeros_like(q)
        for k in range(1,1536):h[:,k]=h[:,k-1]+r*(signal[:,k-1]-h[:,k-1])
        X.append(h)
    mask=(q<=0)&(np.arange(1536)>0)&(np.arange(1536)%8==1)
    if steps is not None:mask&=np.arange(1536)>np.asarray(steps)[:,None]
    return np.column_stack([np.broadcast_to(z,q.shape)[mask]for z in X]),y[mask]*HZ

def solve(X,Y,terms):
    z=np.column_stack([compute(t,X)for t in terms])
    scales=np.maximum(np.sqrt(np.mean(z*z,axis=0)),1e-8)
    w=z/scales
    coef=np.linalg.solve(w.T@w+np.eye(len(terms))*.02,w.T@Y)/scales
    return coef,Y-z@coef

def equation(base,terms,coef,mem):
    model=copy.deepcopy(base)
    block=dict(terms=[(1,(8,6,0,0.),t,0.)for t in terms],
               weights=[[float(w),0.]for w in coef],memory=MEM if mem else [])
    model[2:]=[block,copy.deepcopy(block)]
    return model

def search(base,data,mem,val,truth):
    X,Y=data
    basic=[0,1,2,3,4,5,6,7,8]+([10,11,12] if mem else [])
    def loss(m):
        a,bad,_=rollout(m,val)
        e=scores(a,truth)
        return float(np.mean(e@[10.,1.,.0001,1.,.1])),bad
    init=loss(base)
    start=[0,1,2]
    def round_(parent,history,g):
        old,terms,prior=parent
        _,res=solve(X,Y,terms)
        lib=[t for t in basic if t not in terms]
        for a in basic[1:]:
            lib.extend([(2,a,0,0.),(3,a,0,0.)])
            for b in list(dict.fromkeys(basic[1:]+terms[3:])):
                lib.append((1,a,b,0.))
        lib=[t for t in dict.fromkeys(lib)if t not in terms]
        cand=[]
        for t in lib:
            z=compute(t,X)
            strength=float(abs(z@res)/(1e-8+np.linalg.norm(z)))
            code=str(t[0] if type(t)==tuple else 0)
            cand.append((strength,code,t))
        order=sorted(cand,key=lambda v:-v[0])
        # Keep shared candidates independent of inherited scores.
        pool=order[:4]+[order[k]for k in np.random.default_rng([312,g]).choice(np.arange(4,len(order)),2,replace=False)]
        trials=[];tasks=[]
        for corr,op,t in pool:
            ts=terms+[t]
            w,_=solve(X,Y,ts)
            new=equation(base,ts,w,mem)
            score,bad=loss(new)
            rec=dict(expr=t,op=op,corr=corr,loss=score,clipped=bad,coef=w.tolist())
            trials.append(rec);tasks.append((new,ts,score))
        def choose(h):
            eligible=[i for i,r in enumerate(trials)if not r['clipped'] and r['loss']<prior]
            k=min(eligible,key=lambda i:trials[i]['loss']*(1-.1*h.get(trials[i]['op'],0)),default=None)
            return (parent if k is None else tasks[k]),k
        pick,idx=choose(history);cut,cidx=choose({})
        next_h=history.copy()
        for op in set(r['op']for r in trials):
            reward=np.mean([float(not r['clipped'] and r['loss']<prior) for r in trials if r['op']==op])
            next_h[op]=float(.5*history.get(op,0)+.5*reward)
        return pick,cut,next_h,dict(parent=digest(old),basis=terms,prior=prior,history=history,trials=trials,pick=idx,cut=cidx)
    parent=reset=(base,start,init[0]);h={};logs=[];deploy={}
    for g in (1,2,3):
        parent,cut,h,report=round_(parent,h,g)
        clean,_,_,log=round_((base,start,init[0]),{},g)
        if clean[2]<reset[2]:reset=clean
        logs.append(dict(shared=report,clean=log))
        for name,t in [('learn',parent),('cut',cut),('reset',reset)]:
            deploy[name+str(g)]=t[0]
    return deploy,logs

def train():
    output={}
    for j in (12,21):
        camp=campaigns[j//4]
        p=read(camp/'results/predictions.json')
        row=p['rows'][j%4]
        seed=[s for n in p['seeds']for s in np.random.SeedSequence(n).spawn(2)][j%4]
        a,b,_=inputs(seed)
        _,both=models(j,row,np.vstack([a,b[:24]]))
        base=both[0]
        module=importlib.util.spec_from_file_location('rig',camp/'holdout/plant.py')
        rig=importlib.util.module_from_spec(module);module.loader.exec_module(rig)
        task=row['task']
        x,val=np.split(np.random.default_rng(33190+j).uniform([.68,.68,.03],[1.32,1.32,.97],(48,3)),2)
        ref=rig.trace(task,x,HZ);truth=rig.trace(task,val,HZ)
        info,kicks=pulses(rig.trace,task,base,x,ref)
        dt=[dataset(x,ref)]
        for ar,amount in zip(kicks,[-.5,.5]):
            dt.append(dataset(x[info['idx']],ar,steps=info['steps'],amount=amount))
        combined=tuple(np.concatenate(v)for v in zip(*dt))
        record=dict(x=x.tolist(),validation=val.tolist(),intervention=info,base=digest(base),samples=[len(v[1])for v in dt],
                    runs={},deployed={},programs={})
        for tag,data,mem in [('full',combined,True),('plain',dt[0],True),('static',combined,False)]:
            out,log=search(base,data,mem,val,truth)
            record['runs'][tag]=log
            for key,m in out.items():
                record['deployed'][tag+key]=digest(m)
                record['programs'][digest(m)]=m
            print(j,tag,len(info['idx']),[(l['shared']['pick'],l['shared']['cut'],round(l['shared']['prior'],3))for l in log])
        output[str(j)]=record
    return output

if __name__=='__main__':
    t0=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        rows=train()
        write(F/'results/lock.json',dict(seconds=time.monotonic()-t0,code=sha(F/'flight.py'),rows=rows))
