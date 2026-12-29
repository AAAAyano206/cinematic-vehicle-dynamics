"""Query-blind growth search and work-contribution ablation."""
from archive import *
from invent import compute

def probes(j,g,kind,history):
    if kind=='corner':
        return np.array([[a,b,e]for a in (.68,1.,1.32)for b in (.68,1.,1.32)
                         for e in (.1,.33,.65,.97)])
    rng=np.random.default_rng([77433,j,g])
    if kind=='uniform':return rng.uniform([.68,.68,.03],[1.32,1.32,.97],(36,3))
    x=np.column_stack([(rng.permutation(36)+rng.random(36))/36 for _ in range(3)])
    x[:,:2]=.68+.64*x[:,:2];x[:,2]=.03+.94*x[:,2]**2
    if history is not None:
        x[12:]=np.clip(np.repeat(history,4,axis=0)+rng.normal(size=(24,3))*[.05,.05,.018],
                       [.68,.68,.03],[1.32,1.32,.97])
    return x

def test(model,x):
    a,bad,_=rollout(model,x)
    ratio=abs(a['v'])/(1+10*x[:,2,None])
    return a,ratio.max(1),bad

def propose(model,a,row,x):
    q,v,f=[a[k][row,:1536]for k in ('q','v','f')]
    hits=np.flatnonzero(abs(v)>4*(1+10*x[2]))
    center=int(hits[0])if len(hits) else int(abs(v).argmax())
    X=np.column_stack([np.ones(len(q)),q/.1,v*.1,np.full(len(q),x[0]-1),np.full(len(q),x[1]-1),
        np.full(len(q),x[2]),np.arange(len(q))/1536,np.maximum.accumulate(q)/.1,
        (np.cumsum(f)-f)/480000,np.r_[0.,f[:-1]]/10000])
    ranking=[]
    for stage in [2,3]:
        # Evaluate the same memory protocol as the integrator if present.
        mem=model[stage].get('memory',[])
        values=X
        if mem:
            h=np.zeros((len(q)+1,len(mem)))
            for k in range(len(q)):
                signals=[q[k]/.1,v[k]*.1,max(0,q[k]/.1),max(0,-q[k]/.1),abs(v[k]*.1),f[k]/10000,
                         float(q[k]>0),max(0,v[k]*.1),max(0,-v[k]*.1),*h[k]]
                for l,(feat,rate,gate,w)in enumerate(mem):
                    s=signals[feat]+w[0]*signals[0]+w[1]*signals[1]+w[2]*signals[5]
                    h[k+1,l]=h[k,l]+rate*(s*[True,q[k]>0,q[k]<=0,v[k]<=0][gate]-h[k,l])
            values=np.column_stack([X,h[:-1]])
        mask=(q<=0)&((v<0)==(stage==2))&(np.arange(len(q))>=center-96)&(np.arange(len(q))<=center+32)
        if not mask.any():continue
        for k,(t,w)in enumerate(zip(model[stage]['terms'],model[stage]['weights'])):
            work=np.maximum(0,compute(t,values[mask])*w[0]*v[mask]).sum()/4800
            if work>0:ranking.append((float(work),stage,k))
    return sorted(ranking,reverse=True)[:3]

def research(j,base,xval,yval,edit=None):
    # No access to evaluation coordinates, labels or task names.
    def loss(m):
        a,bad,_=rollout(m,xval)
        return signature(readout(a,4800),yval)['loss']+1000*bad
    def run(parent,g,mode,history=None):
        x=probes(j,g,mode,history)
        a,r,bad=test(parent,x)
        k=int(r.argmax());before=loss(parent)
        best=(before,float(r[k]),parent,None)
        candidates=[]
        if bad or r[k]>8:
            for work,stage,term in propose(parent,a,k,x[k]):
                for factor in (0.,.5):
                    child=copy.deepcopy(parent)
                    if edit is None:child[stage]['weights'][term][0]*=factor
                    else:bound=edit(child,stage,term,factor,xval)
                    _,rate,clips=test(child,x)
                    score=loss(child)
                    info=dict(stage=stage,term=term,expr=parent[stage]['terms'][term],work=work,
                              factor=factor,loss=score,peak=float(rate.max()),clipped=clips)
                    if edit is not None:info['threshold_mps']=10*bound
                    candidates.append(info)
                    if clips<=bad and rate.max()<r[k] and score<=before and (score,rate.max())<best[:2]:
                        best=(score,float(rate.max()),child,len(candidates)-1)
        record=dict(mode=mode,generation=g,parent=digest(parent),winner=digest(best[2]),
                probe=x.tolist(),growth=r.tolist(),bad=bad,prior=before,trials=candidates,
                selected=best[3],loss=best[0])
        return best[2],record,x[np.argsort(-r)[:6]]
    models={};logs={}
    for mode in ['learn','corner','uniform','clean']:
        parent=base;history=None
        for g in range(3):
            if mode=='clean':parent=base
            if mode=='learn' and g:
                k='cut'+str(g+1)
                models[k],logs[k],_=run(parent,g,k)
            k=mode+str(g+1)
            parent,logs[k],archive=run(parent,g,mode,history)
            models[k]=parent
            if mode=='learn':history=archive
    for g in (2,3):
        k=min(['clean'+str(i+1)for i in range(g)],key=lambda name:logs[name]['loss'])
        models['reset'+str(g)]=models[k]
    return models,logs

def main(edit=None):
    output=[]
    for j,(row,x,q,trace,y)in enumerate(cases()):
        base=program(row,'first')
        val=x[3::4]
        models,logs=research(j,base,val,readout(trace(row['task'],val,4800),4800),edit)
        ref=trace(row['task'],q,4800)
        assessed={};names={}
        for k,m in dict(start=base,**models).items():
            key=digest(m)
            if key not in assessed:assessed[key]=measure(m,q,ref,y,row['models']['first']if k=='start'else None)
            names[k]=key
        output.append(dict(task=row['task'],logs=logs,models=names,assessed=assessed))
        print(j,row['task'],[(k,round(max(l['growth']),1),l['selected'])for k,l in logs.items() if l['trials']],flush=True)
    return output
if __name__=='__main__':execute(main,'search')
