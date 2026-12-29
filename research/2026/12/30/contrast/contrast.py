from pathlib import Path
import sys
ROOTDIR=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOTDIR.parent/'2026-12-30-flight'))
from replay import *

def aligned(x,pair,steps):
    k=np.arange(1536)[None,:]
    t=np.asarray(steps)[:,None]+1
    both=np.logical_and.reduce([a['q']<=0 for a in pair])
    good=both[:,:-1]&both[:,1:]
    mask=(k>=t)&(k<t+96)&~np.maximum.accumulate((k>=t)&~good,axis=1)
    result=[]
    for a in pair:
        q,v,f=a['q'][:,:-1],a['v'][:,:-1],a['f']
        X=[np.ones_like(q),q/.1,v*.1,x[:,0,None]-1,x[:,1,None]-1,x[:,2,None],k/1536,
           np.maximum.accumulate(q,1)/.1,(np.cumsum(f,1)-f)/480000,np.column_stack([np.zeros(len(x)),f[:,:-1]])/10000]
        for signal,(_,r,_,_)in zip((v*.1,q>0,np.maximum(q/.1,0)),MEM):
            h=np.zeros_like(q)
            for s in range(1,1536):h[:,s]=h[:,s-1]+r*(signal[:,s-1]-h[:,s-1])
            X.append(h)
        result.append((np.column_stack([np.broadcast_to(z,q.shape)[mask]for z in X]),np.diff(a['v'],axis=1)[mask]*HZ))
    return result,mask.sum(1).tolist()

def search(base,data,paired,contrast,val,truth):
    X,Y=data
    (minus,a),(plus,b)=paired
    weight=np.sqrt(len(Y)/len(a))
    target=np.r_[Y,weight*(b-a)]if contrast else Y
    def vector(t):
        raw=compute(t,X)
        return np.r_[raw,weight*(compute(t,plus)-compute(t,minus))]if contrast else raw
    def fit(terms):
        z=np.column_stack([vector(t) for t in terms])
        scales=np.maximum(np.sqrt((z*z).mean(0)),1e-8)
        w=z/scales
        coef=np.linalg.solve(w.T@w+np.eye(len(terms))*.02,w.T@target)/scales
        return coef,target-z@coef
    pilot=rollout(base,val)[0]
    def measure_dev(p):
        a,bad,_=replay(p,val,pilot['v'][:,1])
        prefix(pilot,a)
        e=scores(a,truth)
        return float(np.mean(e@[10.,1.,.0001,1.,.1])),bad,e
    init,_,e0=measure_dev(base)
    basic=[1,2,3,4,5,6,7,8,10,11,12]
    def propose(parent,hist,g,restart=False):
        m,terms,old,errors=parent
        _,res=fit(terms)
        lib=list(basic)
        for i in basic:
            lib.extend([(2,i,0,0.),(3,i,0,0.)])
            for j in basic+terms[3:]:
                if isinstance(j,int)and j<i:continue
                lib.append((1,i,j,0.))
        choices=[]
        for term in dict.fromkeys(lib):
            if term in terms:continue
            z=vector(term)
            gain=float(abs(z@res)/(np.linalg.norm(z)+1e-9))
            family='raw'if isinstance(term,int)else ('compound'if isinstance(term[2],tuple)else str(term[0]))
            choices.append((term,gain,family))
        def order(h):
            return sorted(choices,key=lambda item:-item[1]*np.exp(h.get(item[2],0)))[:6]
        def attempt(options):
            winner=parent;selected=None;trials=[]
            for t,strength,op in options:
                ts=terms+[t];w,_=fit(ts)
                child=equation(base,ts,w,True)
                loss,bad,err=measure_dev(child)
                trials.append(dict(expr=t,gain=strength,op=op,loss=loss,clips=bad,coef=w.tolist(),
                    harm=int((err>errors).any(1).sum()),hash=digest(child)))
                if not bad and loss<winner[2]:
                    winner=(child,ts,loss,err);selected=len(trials)-1
            return winner,dict(trials=trials,selected=selected,prior=old,parent=digest(m),winner=digest(winner[0]))
        win,logs=attempt(order(hist))
        cut,clog=(win,logs) if restart else attempt(order({}))
        h=hist.copy()
        for family in sorted({r['op'] for r in logs['trials']}):
            update=np.mean([np.clip((old-r['loss'])/(old+1e-9),-1,1)if not r['clips']else -1
                            for r in logs['trials']if r['op']==family])
            h[family]=float(.5*h.get(family,0)+.5*update)
        return win,cut,h,dict(history=hist,main=logs,cut=clog,pool=len(choices),pool_hash=digest(choices))
    start=(base,[0,1,2],init,e0)
    parent=reset=start
    h={};deployed={};logs=[]
    for g in (1,2,3):
        parent,cut,h,main=propose(parent,h,g)
        # Restart from the same root, with the same features and six trials.
        fresh,_,_,freshlog=propose(start,{},g,True)
        if fresh[2]<reset[2]:reset=fresh
        main['reset']=freshlog['main'];logs.append(main)
        for tag,arm in [('learn',parent),('cut',cut),('reset',reset)]:
            deployed[tag+str(g)]=arm[0]
    return deployed,logs

def training():
    old=read(F/'results/lock.json')['rows']
    out={}
    for key,r in old.items():
        j=int(key)
        camp=campaigns[j//4]
        p=read(camp/'results/predictions.json')
        row=p['rows'][j%4]
        seed=[s for n in p['seeds']for s in np.random.SeedSequence(n).spawn(2)][j%4]
        a,b,_=inputs(seed)
        _,pair=models(j,row,np.vstack([a,b[:24]]))
        base=pair[0];assert digest(base)==r['base']
        mod=importlib.util.spec_from_file_location('rig',camp/'holdout/plant.py')
        rig=importlib.util.module_from_spec(mod);mod.loader.exec_module(rig)
        x,val=np.array(r['x']),np.array(r['validation'])
        ref=rig.trace(row['task'],x,HZ);truth=rig.trace(row['task'],val,HZ)
        info,kicks=pulses(rig.trace,row['task'],base,x,ref)
        assert info==r['intervention']
        dt=[dataset(x,ref)]
        for ar,amount in zip(kicks,[-.5,.5]):
            dt.append(dataset(x[info['idx']],ar,steps=info['steps'],amount=amount))
        data=tuple(np.concatenate(v)for v in zip(*dt))
        paired,counts=aligned(x[info['idx']],kicks,info['steps'])
        record=dict(base=digest(base),counts=counts,raw=len(data[1]),runs={},programs={},deployed={})
        for tag in ['raw','delta']:
            deployed,logs=search(base,data,paired,tag=='delta',val,truth)
            record['runs'][tag]=logs
            for arm,program_ in deployed.items():
                record['deployed'][tag+arm]=digest(program_)
                record['programs'][digest(program_)]=program_
            print(key,tag,sum(counts),[(l['main']['selected'],l['cut']['selected'],round(l['main']['prior'],4))for l in logs])
        out[key]=record
    return out

if __name__=='__main__':
    start=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp));compile_replay(Path(tmp))
        rows=training()
        write(ROOTDIR/'results/lock.json',dict(rows=rows,code=sha(ROOTDIR/'contrast.py'),
              source=sha(F/'results/lock.json'),seconds=time.monotonic()-start))
