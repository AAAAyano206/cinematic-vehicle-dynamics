"""Residual -> local response law -> reusable rule for making later laws."""
from invent import *
import invent

def times(a,b):
    return b if a==0 else a if b==0 else node(1,a,b)

def solve(d,terms):
    X,y=d
    if len(X)<20:return regress(d,[0],False)
    # Learn unconstrained front reaction on the active set, then rectify at rollout.
    # Seek a separate applied load plus a multiple of the measured reaction.
    trigger=boundary(X,y)
    if trigger:
        terms=[t if type(t)==tuple and t[0]==1 and t[1]==trigger
               else node(1,trigger,t) for t in terms]
    terms=list(dict.fromkeys(terms))
    B=np.column_stack([compute(t,X)for t in terms])
    scale=np.maximum(1e-7,np.sqrt(np.mean(B**2,axis=0)))
    B=B/scale
    active=y[:,1]>0
    def ls(A,b):
        return np.linalg.solve(A.T@A+1e-6*np.eye(A.shape[1]),A.T@b)
    w=ls(B[active],y[active,1]) if active.sum()>10 else np.zeros(B.shape[1])
    a=ls(np.column_stack((B,y[:,1]/1e4)),y[:,0])
    r=float(a[-1]/1e4)
    if r>=0 or r<-.5:
        r=0.;a=np.r_[ls(B,y[:,0]),0.]
    return dict(terms=terms,weights=np.column_stack((a[:-1]/scale,w/scale)).tolist(),reaction=r)

def residual(d,m):
    X,y=d
    b=np.column_stack([compute(t,X) for t in m['terms']])@m['weights']
    b[:,1]=np.maximum(b[:,1],0)
    b[:,0]+=m.get('reaction',0.)*b[:,1]
    return (y-b)/(np.std(y,axis=0)+1.)

def induction(d,m,commands,epoch):
    # Fit a program over coordinates and *functions* of coordinates. The program
    # writes its own refinement priorities and composes prior law arguments.
    X,y=d
    if len(y)<20:return []
    z=residual(d,m)
    if np.max(abs(z))<1e-10:return []
    pool=list(range(1,10))
    for c in commands:
        p=c['mod']
        if p and len(repr(p))<80:pool.append(times(c['axis'],p))
    M=np.column_stack([compute(t,X)for t in [0,*pool]])
    M/=np.maximum(np.sqrt(np.mean(M*M,axis=0)),1e-9)
    ranked=[]
    for j in range(1,10):
        order=np.argsort(X[:,j]);x=X[order,j]
        if np.ptp(x)<1.e-9:continue
        # Pilot fit estimates the energy explainable by an unknown curve of x
        # multiplied by each candidate modifier. Use whole residual vectors.
        idx=np.linspace(0,len(x),min(25,len(x)//12+1),dtype=int)[:-1]
        norm=np.add.reduceat(M[order]**2,idx,axis=0)+1.e-6
        sums=np.add.reduceat(M[order,:,None]*z[order,None,:],idx,axis=0)
        score=((sums**2).sum(-1)/norm).sum(0)
        for col in np.argsort(-score)[:3]:
            if col==j:continue
            # Infer a refinement schedule (which branch to subdivide next)
            # from where the piecewise fit has unsatisfied error.
            density=np.cumsum(np.linalg.norm(z[order]*M[order,col,None],axis=1))
            if density[-1]<=1e-10:continue
            density/=density[-1]
            bins=[(0.,1.)];program=[];knots=[]
            for _ in range(8):
                options=[]
                for h,(a,b) in enumerate(bins):
                    left,right=np.searchsorted(density,[a,b])
                    if right-left<36 or x[right]-x[left]<1e-8:continue
                    options.append(((b-a)*(x[right]-x[left]),h,a,b))
                if not options:break
                _,h,a,b=max(options)
                fraction=(a+b)/2
                point=float(x[np.searchsorted(density,fraction)])
                bins[h:h+1]=[(a,fraction),(fraction,b)]
                program.append(h);knots.append(point)
            ranked.append(dict(power=float(score[col]),axis=j,mod=([0]+pool)[col],
                   script=program,knots=knots))
    return sorted(ranked,key=lambda c:-c['power'])

def compile_law(rules,commands,slot,epoch):
    extra=[];used=[]
    if not rules:return extra,used
    # Re-execute data-induced split instructions on the NEW residual measure.
    for i in range(2+(slot%3)):
        rule=rules[(i+slot//3+epoch-1)%len(rules)]
        axis,mod=rule['axis'],rule['mod']
        script=rule['script']
        if commands and i<len(commands):
            inherited=commands[i]
            # An inherited program chooses the topology, only the new data choose values.
            script=inherited['script']+script
            mod=times(mod,inherited['mod']) if slot%2 and len(repr(mod))+len(repr(inherited['mod']))<72 else mod
        extra.extend([times(axis,mod),times(times(axis,axis),mod)])
        indices=[];unused=list(range(len(rule['knots'])))
        for split in script:
            if not unused or len(indices)>=2+slot:break
            indices.append(unused.pop(split%len(unused)))
        extra.extend(times(mod,node(4,axis,k=rule['knots'][k])) for k in indices)
        used.append(dict(axis=axis,mod=mod,script=script[:8],chosen=indices))
    return extra,used

def research(x,s):
    train=np.arange(48)%4!=3
    data=rows(x[train],{k:a[train]for k,a in s.items()})
    xt=x[~train];truth=readout({k:a[~train]for k,a in s.items()},4800)
    old,_=invent.research(x,s)
    # Recover the exact same common ancestor under every counterfactual.
    basic=[0,1,2,3,4,5,6,times(1,3),times(2,4)]
    base=old['first']
    cache={}
    def value(p):
        key=digest(p)
        if key not in cache:cache[key]=evaluate(p,xt,truth)
        return cache[key]
    def safe(a,b):
        return bool(not a['bad'] and a['loss']<b['loss'] and
            (b['bad'] or (a['tail']<=b['tail'] and np.all(np.array(a['miss'])<=b['miss'])
            and np.all(np.array(a['mean'])<=np.array(b['mean'])+1.e-10))))
    empty=[[] for _ in data]
    def induce_editor(trials,old):
        # Credit improvements by event. Learn which other stage to borrow a
        # compositional rule from across the current population, not an ID.
        start=np.array(old['mean'])
        gain=start-np.array([r['score']['mean'] for r in trials])
        gain/=np.maximum(start,1.e-9)
        editor=[]
        for target,fields in enumerate(((0,1),(2,3),(4,5),(4,5))):
            votes=gain[:,fields].min(axis=1)
            leaders=np.argsort(-votes)
            program=[]
            for idx in leaders:
                if trials[idx]['score']['bad']:continue
                genes=trials[idx]['script'][target]
                if not genes:continue
                new=deepcopy(genes[0])
                for other in genes[1:]:
                    if other['axis']==new['axis']:continue
                    # Residual search writes a cross-variable proposal rule.
                    if len(repr(new['mod']))<55:
                        new['mod']=times(new['mod'],other['axis'])
                    new['script']=(new['script'][::2]+other['script'][1::2])[:8]
                    break
                new.update(origin=int(idx),credit=float(votes[idx]))
                program.append(new)
                if len(program)==3:break
            editor.append(program)
        return editor
    def cycle(parent,commands,epoch,mode):
        old=value(parent)
        ranked=[induction(d,m,c,epoch)for d,m,c in zip(data,parent,commands)]
        trials=[]
        for slot in range(6):
            proposal=[];scripts=[]
            for j,d in enumerate(data):
                extra,script=compile_law(ranked[j],commands[j],slot,epoch)
                seed=list(dict.fromkeys(basic+(base if mode.startswith('cut') else parent)[j]['terms']))
                proposal.append(solve(d,seed+extra))
                scripts.append(script)
            trials.append(dict(slot=slot,program=proposal,script=scripts,score=value(proposal)))
        best=min(trials,key=lambda a:a['score']['loss'])
        current=old;chosen=parent;log=[]
        for j in np.argsort(-np.array(metrics_target(old)),kind='stable').tolist():
            test=chosen.copy();test[j]=best['program'][j]
            a=value(test);accept=safe(a,current)
            log.append(dict(stage=j,score=a,accepted=accept))
            if accept:current=a;chosen=test
        joint=None
        for a in trials:
            if safe(a['score'],current):
                current=a['score'];chosen=a['program'];joint=a['slot']
        return dict(prior=old,mode=mode,editor=commands,trials=trials,ranked=[r[:7]for r in ranked],
                    guarded=chosen,result=current,rewritten=induce_editor(trials,old),actions=log,
                    joint=joint,raw=best['program'])
    log={'first':cycle(base,empty,1,'first')}
    methods=dict(start=base,first=log['first']['guarded'])
    for g,pr,now,suf in [(2,'first','second',''),(3,'second','third','3')]:
        for key in [now,'cut'+suf,'frozen'+suf,'restart'+suf]:
            p=base if key.startswith('restart')else methods[pr]
            cmd=empty if key.startswith(('frozen','restart'))else log[pr]['rewritten']
            log[key]=cycle(p,cmd,g,key)
            methods[key]=log[key]['guarded']
        methods['raw'+suf]=log[now]['raw']
        for j in range(4):
            branch=methods[now].copy();branch[j]=methods[pr][j]
            methods[f'remove{j}g{g}']=branch
    log['clean']=[cycle(base,empty,g,'clean')for g in (4,5,6)]
    for end,k in [(2,'clean'),(3,'clean3')]:
        methods[k]=min(log['clean'][:end],key=lambda a:a['result']['loss'])['guarded']
    methods.update(old1=old['first'],old2=old['second'])
    return methods,log
