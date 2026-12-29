from pathlib import Path
import sys
ROOTDIR=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOTDIR.parent/'2026-12-30-flight'))
from replay import *

STENCIL=np.array([[0,0],[-.001,0],[.001,0],[0,-.05],[0,.05]])
def intervene(trace,task,x,k):
    # Change only the current node, before the force calculation. History has
    # already been advanced through the preceding step in each replicated world.
    bank=trace.__globals__['_PLANTS']
    entry=bank[task]
    step=0
    def wrapped(q,v,*args):
        nonlocal step
        active=np.repeat(k,5)==step
        q[active]+=np.tile(STENCIL[:,0],len(k))[active]
        v[active]+=np.tile(STENCIL[:,1],len(k))[active]
        step+=1
        return entry[1](q,v,*args)
    bank[task]=(entry[0],wrapped,*entry[2:])
    try:branch=trace(task,np.repeat(x,5,axis=0),HZ)
    finally:bank[task]=entry
    return branch

def observe(trace,task,base,x,training):
    a=trace(task,x,HZ)
    q,v=a['q'][:,:-1],a['v'][:,:-1]
    ok=(q<-.0011)&(v<-.051)
    i=np.flatnonzero(ok.any(1))
    if training:
        pilot=rollout(base,x)[0]
        k=np.where(ok,abs(pilot['v'][:,:-1]-v),-1).argmax(1)[i]
    else:k=ok.argmax(1)[i]
    b=intervene(trace,task,x[i],k)
    for name in ('q','v','f'):
        assert np.array_equal(b[name][::5],a[name][i])
        mask=np.arange(b[name].shape[1])<k[:,None]
        for j in range(1,5):assert np.array_equal(b[name][j::5][mask],a[name][i][mask])
    h=np.arange(5*len(k));s=k.repeat(5)
    Q=b['q'][h,s];Vv=b['v'][h,s]
    assert (Q<0).all()and(Vv<0).all()
    delta=np.stack([Q,Vv],1).reshape(-1,5,2)
    axes=(delta[:,[2,4]]-delta[:,[1,3]])/[.002,.1]
    assert np.allclose(axes,np.eye(2),atol=1e-10)
    target=(b['v'][h,s+1]-Vv)*HZ
    xx=np.repeat(x[i],5,axis=0)
    peak=np.maximum.accumulate(q,1)[i,k].repeat(5)
    imp=(np.cumsum(a['f'],1)[i,k-1]/480000).repeat(5)
    X=np.column_stack([np.ones(len(h)),Q/.1,Vv*.1,xx[:,0]-1,xx[:,1]-1,xx[:,2],s/1536,
                       peak/.1,imp,a['f'][i,k-1].repeat(5)/10000,np.zeros((len(h),3))])
    mem=base[2].get('memory',[])
    if mem:
        assert len(mem)==1 and mem[0][0]==2 and mem[0][2]==3
        _,rate,_,w=mem[0]
        signal=(np.maximum(0,q/.1)+w[0]*q/.1+w[1]*v*.1+w[2]*a['f']/10000)*(v<=0)
        ar=np.zeros_like(signal)
        for n in range(1,1536):ar[:,n]=ar[:,n-1]+rate*(signal[:,n-1]-ar[:,n-1])
        X[:,10]=ar[i,k].repeat(5)
    return X,target,dict(index=i.tolist(),steps=k.tolist(),axes=axes.tolist(),target=target.reshape(-1,5).tolist(),
                        states=X[::5].tolist(),inputs=x.tolist())

def predict(p,X):
    b=p[2]
    return sum(compute(t,X)*w[0] for t,w in zip(b['terms'],b['weights']))

def rows(z,paired):
    z=z.reshape(-1,5)
    return np.concatenate([z[:,0],z[:,2]-z[:,1],z[:,4]-z[:,3]]) if paired else z[:,0]

def proposals(p,X,A,paired):
    res=rows(A-predict(p,X),paired)
    size=len(X)//5
    # Anchored affine update. Learn both event boundary and its active direction.
    result=[]
    features=[1,2,7,8]+([10] if p[2].get('memory')else [])
    for d in features:
        for op in (8,9):
            for quant in (.15,.4,.6,.85):
                level=float(np.quantile(X[::5,d],quant))
                gate=(op,d,0,level)
                enabled=compute(gate,X)[::5]>0
                if enabled.sum()<3:continue
                terms=[(1,gate,k,0.)for k in (0,1,2)]
                B=np.column_stack([rows(compute(t,X),paired)for t in terms])
                weight=np.ones(len(res))
                if paired:weight[size:2*size]=10;weight[2*size:]=5
                W=B*weight[:,None];r=res*weight
                coef=np.linalg.solve(W.T@W+.1*np.eye(3),W.T@r)
                gain=float((r@r-np.sum((r-W@coef)**2))/(1e-8+r@r))
                result.append(dict(gate=gate,terms=terms,coef=coef.tolist(),gain=gain,coverage=int(enabled.sum()),family=str((d,op))))
    return result

def evolve(base,X,A,paired,val,truth):
    def stats(p):
        a,bad,_=rollout(p,val)
        prefix(pilot,a)
        e=scores(a,truth)
        return float(np.mean(e@[10.,1.,.0001,1.,.1])),bad,e
    pilot=rollout(base,val)[0]
    init=stats(base)
    def run(parent,history):
        old,_,errors=stats(parent)
        pool=proposals(parent,X,A,paired)
        chosen=sorted(pool,key=lambda v:-v['gain']*np.exp(history.get(v['family'],0)))[:6]
        assert len(chosen)==6
        trials=[];best=old;model=parent;idx=None
        for item in chosen:
            child=copy.deepcopy(parent)
            child[2]['terms'].extend(item['terms'])
            child[2]['weights'].extend([[w,0.] for w in item['coef']])
            loss,bad,e=stats(child)
            harm=int((e>errors).any(1).sum())
            cost=loss+old*.5*harm/len(val)
            trials.append(dict(**item,loss=loss,clips=bad,harm=harm,cost=cost,model=digest(child)))
            if not bad and cost<best:
                best=cost;model=child;idx=len(trials)-1
        h=history.copy()
        for tag in sorted(set(z['family']for z in trials)):
            reward=np.mean([np.clip(1-z['cost']/old,-1,1)if not z['clips']else -1 for z in trials if z['family']==tag])
            h[tag]=float(.5*h.get(tag,0)+.5*reward)
        return model,h,dict(pool=digest(pool),history=history,parent=digest(parent),prior=old,trials=trials,selected=idx,winner=digest(model),cost=best)
    parent=reset=base;hist={};best=init[0];logs=[];models_={}
    for g in (1,2,3):
        cut,_,c=run(parent,{})
        parent,hist,l=run(parent,hist)
        assert c['pool']==l['pool']
        fresh,_,f=run(base,{})
        if f['cost']<best:best=f['cost'];reset=fresh
        logs.append(dict(main=l,cut=c,clean=f))
        for key,p in [('learn',parent),('cut',cut),('reset',reset)]:models_[key+str(g)]=p
    return logs,models_

def train():
    old=read(F/'results/lock.json')['rows']
    output={}
    for key,r in old.items():
        j=int(key);camp=campaigns[j//4]
        p=read(camp/'results/predictions.json')
        row=p['rows'][j%4]
        seed=[s for n in p['seeds']for s in np.random.SeedSequence(n).spawn(2)][j%4]
        a,b,_=inputs(seed)
        _,pair=models(j,row,np.vstack([a,b[:24]]))
        base=pair[0];assert digest(base)==r['base']
        mod=importlib.util.spec_from_file_location('rig',camp/'holdout/plant.py')
        rig=importlib.util.module_from_spec(mod);mod.loader.exec_module(rig)
        x,val=np.array(r['x']),np.array(r['validation'])
        X,A,info=observe(rig.trace,row['task'],base,x,True)
        truth=rig.trace(row['task'],val,HZ)
        record=dict(base=digest(base),probe=info,runs={},programs={},deployed={})
        for tag in ('center','axes'):
            logs,out=evolve(base,X,A,tag=='axes',val,truth)
            record['runs'][tag]=logs
            for arm,m in out.items():
                record['deployed'][tag+arm]=digest(m)
                record['programs'][digest(m)]=m
            print(key,tag,len(info['index']),[(l['main']['selected'],l['main']['winner']==l['cut']['winner'],round(l['main']['cost'],5))for l in logs])
        output[key]=record
    return output
if __name__=='__main__':
    start=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        records=train()
        write(ROOTDIR/'results/lock.json',dict(rows=records,seconds=time.monotonic()-start,
              code=sha(ROOTDIR/'tangent.py'),source=sha(F/'results/lock.json')))
