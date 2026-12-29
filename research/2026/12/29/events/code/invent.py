"""Induce equations, then synthesize grammar productions from the fitted subtrees."""
from common import *
from metric import readout,signature
from copy import deepcopy

# Expression leaves: 1, position, velocity, material coordinates, excitation,
# elapsed time, running maximum, impulse up to but excluding this step, previous load.
NAMES=['one','q','v','s','d','e','t','maxq','J','prev']
OPS=['id','mul','abs','root','above','sin','cos','below','on','off']
def node(op,a,b=0,k=0.):return (op,a,b,float(k))

def compute(expr,X):
    if type(expr)==int:return X[:,expr]
    op,a,b,k=expr
    u=compute(a,X)
    if op==1:z=u*compute(b,X)
    elif op==2:z=abs(u)
    elif op==3:z=np.sqrt(abs(u))
    elif op==4:z=np.maximum(0,u-k)
    elif op==5:z=np.sin(u*k)
    elif op==6:z=np.cos(u*k)
    elif op==7:z=np.maximum(0,k-u)
    elif op==8:z=(u>k).astype(float)
    elif op==9:z=(u<k).astype(float)
    else:raise ValueError(op)
    return np.clip(z,-1e5,1e5)

def rows(x,s):
    q=s['q'][:,:-1];v=s['v'][:,:-1];f=s['f']
    phase=np.where(q>0,np.where(v>0,0,1),np.where(v<0,2,3))
    acc=np.diff(s['v'],axis=1)*4800
    peak=np.maximum.accumulate(q,axis=1)
    J=(f.cumsum(1)-f)/4800
    prev=np.column_stack([np.zeros(len(x)),f[:,:-1]])
    out=[]
    for j in range(4):
        i,k=np.where(phase==j)
        if len(i)>2600:
            idx=np.random.default_rng(971+j).choice(len(i),2600,replace=False)
            i,k=i[idx],k[idx]
        X=np.column_stack([np.ones(len(i)),q[i,k]/.1,v[i,k]*.1,x[i,0]-1,x[i,1]-1,x[i,2],
                           k/1536,peak[i,k]/.1,J[i,k]/100,prev[i,k]/10000])
        out.append((X,np.column_stack([acc[i,k],f[i,k]])))
    return out

def boundary(X,y):
    # Infer an exact zero-response region and its separating feature, if one exists.
    active=np.max(abs(y),axis=1)>1.e-9
    if active.sum()<8 or (~active).sum()<8:return None
    trials=[]
    for j in range(1,X.shape[1]):
        lo=X[active,j];hi=X[~active,j]
        for op,left,right in ((8,hi.max(),lo.min()),(9,lo.max(),hi.min())):
            if left<right:
                trials.append(((right-left)/(np.ptp(X[:,j])+1.e-10),node(op,j,k=(left+right)*.5)))
    return max(trials)[1] if trials else None

def regress(data,terms,prune):
    X,y=data
    terms=list(dict.fromkeys(terms))
    if len(y)<12:return dict(terms=[0],weights=[[0.,0.]],fit=0.)
    trigger=boundary(X,y)
    if trigger:
        # Apply the discovered discontinuity to the ENTIRE acceleration and load law.
        terms=[t if isinstance(t,tuple)and t[0]==1 and t[1]==trigger else node(1,trigger,t)
               for t in terms]
        terms=list(dict.fromkeys(terms))
    B=np.column_stack([compute(t,X) for t in terms])
    scale=np.sqrt(np.mean(B**2,0))+1e-9
    B/=scale
    # Remove weak contributions jointly for acceleration and reaction force.
    keep=np.arange(len(terms))
    for step in range(3):
        A=B[:,keep]
        ridge=1.e-6*np.eye(len(keep))
        w=np.linalg.solve(A.T@A+ridge,A.T@y)
        if step==2 or not prune:break
        effect=np.max(abs(w)/(np.std(y,0)+1),axis=1)
        idx=np.flatnonzero((effect>1e-4)|(keep==0))
        if len(idx)==len(keep):break
        keep=keep[idx]
    residual=y-A@w
    return dict(trigger=trigger,terms=[terms[j]for j in keep],weights=(w/scale[keep,None]).tolist(),
                fit=float(np.linalg.norm(residual)/(np.linalg.norm(y)+1.e-9)))

def features(data,prior):
    X,y=data
    if len(y)<12:return [1,2,3],[(1,.1)],[1.]
    A=np.column_stack([compute(t,X)for t in prior['terms']])
    err=y-A@prior['weights']
    err[:,0]-=prior.get('reaction',0.)*y[:,1]
    e=err[:,0]/(np.std(y[:,0])+1)+err[:,1]/(np.std(y[:,1])+1)
    # Look for slopes and changepoints against the residual, not against test labels.
    ranks=[];knots=[]
    for j in range(1,X.shape[1]):
        order=np.argsort(X[:,j])
        z=X[order,j]
        if np.ptp(z)<1e-9:continue
        heights=(e[order]-e.mean()).cumsum()
        valid=np.flatnonzero(np.diff(z)>1e-9)
        k=valid[np.argmax(abs(heights[valid]))]
        ranks.append((abs(heights[k]),j))
        knots.append((abs(heights[k]),j,float((z[k]+z[k+1])/2)))
    ranked=[j for _,j in sorted(ranks,reverse=True)]
    knots=[(j,k)for _,j,k in sorted(knots,reverse=True)]
    omega=np.linspace(1,32,64)
    corr=abs(np.exp(1j*X[:,6,None]*omega).T@e)
    freq=omega[np.argsort(-corr)[:3]].tolist()
    return ranked or [1],knots or [(1,.0)],freq

def evaluate(program,x,s):
    state,bad,counts=rollout(program,x)
    pred=readout(state,4800)
    score=signature(pred,s)
    score['loss']+=1000*bad
    score.update(bad=bad,visits=counts)
    return score

def symbolic(expr):
    # Lift a selected expression back into a generator by replacing leaves
    # with data-dependent placeholders. Materialize on a new residual ranking.
    if type(expr)==int:return ('arg',expr)
    op,a,b,k=expr
    return ('apply',op,symbolic(a),symbolic(b),k)

def expand(template,ranked,offset):
    if template[0]=='arg':
        j=template[1]
        return ranked[(offset+j)%len(ranked)] if j else 0
    _,op,a,b,k=template
    return node(op,expand(a,ranked,offset),expand(b,ranked,offset),k)

def propose(feat,grammar,slot,g):
    ranking,knots,frequencies=feat
    def at(i):return ranking[i%len(ranking)]
    z=[at(slot),at(slot+1),1,2,3,4]
    a,b=knots[slot%len(knots)]
    w=frequencies[slot%len(frequencies)]
    out=[]
    for j in dict.fromkeys(z):
        out.extend([node(1,j,1),node(1,j,2)])
    if slot%3!=1:out.extend([node(4,a,k=b),node(7,a,k=b)])
    if slot%3!=0:out.extend([node(5,6,k=w),node(6,6,k=w)])
    if slot%2==0:out.extend([node(1,1,node(3,1)),node(1,node(1,1,2),4)])
    for i,tree in enumerate(grammar):
        out.append(expand(tree,ranking,slot+i+g))
    return out

INITIAL=[symbolic(node(1,1,2)),symbolic(node(3,1)),symbolic(node(2,2))]
def rewrite(hist,focus):
    # Construct executable productions by splicing two high-value derivations.
    winners=sorted(hist,key=lambda r:r['validation']['loss'])[:3]
    candidates=[]
    for entry in winners:
        m=entry['program'][focus]
        terms=[(np.linalg.norm(w),repr(t),t) for t,w in zip(m['terms'],m['weights'])
               if not isinstance(t,int) and len(repr(t))<110]
        candidates.extend(symbolic(t)for _,_,t in sorted(terms,reverse=True)[:2])
    if not candidates:return INITIAL
    result=[]
    for i,term in enumerate(candidates[:3]):
        other=candidates[(i+1)%len(candidates)]
        result.extend([term,('apply',1,term,other,0.)])
    return result

def metrics_target(score):
    a,b,c,d,e,f=score['mean']
    return [a/100+b,c+d,e+f,e+f]

def reaction(data):
    # Induce a sparse balance between measured force and acceleration.
    # Discover the unforced component and use the coupled form only when supported.
    X,y=data
    if len(y)<30 or y[:,1].std()<1e-6:return None
    f=y[:,1]
    target=y[:,0]
    err0=np.std(target)+1.e-9
    for terms in ([0],[0,1],[0,2],[0,1,2],[0,1,2,6],[0,1,2,3,4,5,6]):
        M=np.column_stack([X[:,terms],f])
        w=np.linalg.lstsq(M,target,rcond=None)[0]
        if w[-1]<0 and np.std(target-M@w)<.005*err0:
            return terms,w.tolist()
    return None

def attach(m,link):
    if link is None:return m
    terms,w=link
    z=deepcopy(m)
    z['reaction']=w[-1]
    for a in z['weights']:a[0]=0.
    for j,c in zip(terms,w[:-1]):
        if j in z['terms']:z['weights'][z['terms'].index(j)][0]=c
        else:z['terms'].append(j);z['weights'].append([c,0.])
    return z

def research(x,s):
    # Fit on 36 complete trajectories. Twelve held-support traces audit open-loop rollouts.
    train=np.arange(48)%4!=3
    data=rows(x[train],{k:a[train] for k,a in s.items()})
    xt=x[~train]
    truth=readout({k:a[~train] for k,a in s.items()},4800)
    basic=list(range(7))
    base=[regress(d,basic,False)for d in data]
    links=list(map(reaction,data))
    def cycle(parent,grammar,g,mode):
        old=evaluate(parent,xt,truth)
        feat=[features(d,m)for d,m in zip(data,parent)]
        trials=[]
        for slot in range(6):
            candidate=[]
            for j,d in enumerate(data):
                seed=basic if mode.startswith(('cut','restart')) else parent[j]['terms']
                extra=propose(feat[j],grammar,slot,g)
                candidate.append(attach(regress(d,[*seed,*extra],bool(slot%2)),links[j] if slot%3!=1 else None))
            result=evaluate(candidate,xt,truth)
            trials.append(dict(slot=slot,program=candidate,validation=result))
        best=min(trials,key=lambda a:a['validation']['loss'])
        # Each of four event interventions has a distinct contribution audit.
        accepted=deepcopy(parent);current=old;actions=[]
        for j in np.argsort(-np.array(metrics_target(old)),kind='stable').tolist():
            test=deepcopy(accepted)
            test[j]=best['program'][j]
            v=evaluate(test,xt,truth)
            active=(v['loss']<current['loss'] and v['bad']==0 and
                    np.all(np.array(v['miss'])<=current['miss']) and v['tail']<=min(current['tail'],old['tail']))
            actions.append(dict(phase=j,test=v,accepted=bool(active)))
            if active:accepted=test;current=v
        # Test the coupled counterfactual. It may bypass a sequence of harmful intermediates.
        # Select among all joint trials on held support only; account for every attempt.
        old_joint=current
        for intervention in trials:
            val=intervention['validation']
            improves=(val['loss']<current['loss'] and val['bad']==0 and
                      (current['bad']>0 or (np.all(np.array(val['miss'])<=current['miss'])
                      and val['tail']<=min(current['tail'],old['tail']))))
            if improves:accepted=intervention['program'];current=val
        joint=current is not old_joint
        focus=int(np.argmax(metrics_target(current)))
        return dict(mode=mode,prior=old,editor=grammar,candidates=trials,slot=best['slot'],
                    raw=best['program'],actions=actions,guarded=accepted,result=current,
                    joint=joint,focus=focus,rewritten=rewrite(trials,focus))
    log={}
    first=cycle(base,INITIAL,1,'first')
    log['first']=first
    methods=dict(start=base,first=first['guarded'])
    for mode in ['second','cut','frozen','restart']:
        p=base if mode=='restart'else first['guarded']
        grammar=INITIAL if mode in ('frozen','restart') else first['rewritten']
        log[mode]=cycle(p,grammar,2,mode)
        methods[mode]=log[mode]['guarded']
    methods['raw']=log['second']['raw']
    # A second recursive rewrite. Fork the same parent and matched trial count.
    two=log['second']
    for mode in ['third','cut3','frozen3','restart3']:
        parent=base if mode=='restart3'else two['guarded']
        grammar=INITIAL if mode in ('restart3','frozen3') else two['rewritten']
        log[mode]=cycle(parent,grammar,3,mode)
        methods[mode]=log[mode]['guarded']
    methods['raw3']=log['third']['raw']
    # Spend the same 3 x 6 budget without any inherited program or grammar.
    # Each round starts afresh. Select by validation only; no feedback between rounds.
    isolated=[cycle(base,INITIAL,g,'restart-clean') for g in (4,5,6)]
    log['clean']=isolated
    methods['clean']=min(isolated[:2],key=lambda a:a['result']['loss'])['guarded']
    methods['clean3']=min(isolated,key=lambda a:a['result']['loss'])['guarded']
    # Separate ablations. Both re-use the measured interventions and the same parent.
    for g,suffix in [('second',''),('third','3')]:
        original=first['guarded'] if g=='second' else log['second']['guarded']
        for phase in range(4):
            branch=deepcopy(methods[g])
            branch[phase]=original[phase]
            methods['remove'+str(phase)+'g'+str(2 if not suffix else 3)]=branch
    return methods,log
