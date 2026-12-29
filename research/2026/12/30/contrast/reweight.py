from contrast import *
import contrast as experiment

def search(base,data,paired,contrast,val,truth):
    if not contrast:
        # Restore previously frozen comparator, without a second search.
        r=next(r for r in read(ROOTDIR/'results/lock.json')['rows'].values() if r['base']==digest(base))
        return {k[5:]:unpack(r['programs'][v]) for k,v in r['deployed'].items() if k.startswith('delta')},r['runs']['delta']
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
        informative=np.abs(b-a)>1e-8
        strength=np.ones(len(target))
        def errors(c):
            pred=z@c
            bad=(np.sign(pred[len(Y):])!=np.sign(b-a))&informative
            return bad,(int(bad.sum()),float(np.mean((target-pred)**2)))
        bad,best=errors(coef)
        history=[best]
        for iteration in range(4):
            if not bad.any():break
            strength[len(Y):][bad]*=2
            trial=np.linalg.solve(w.T@(strength[:,None]*w)+np.eye(len(terms))*.02,w.T@(strength*target))/scales
            bad,metric=errors(trial)
            history.append(metric)
            if metric<best:
                coef=trial;best=metric
        return coef,target-z@coef,history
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
        _,res,_=fit(terms)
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
                ts=terms+[t];w,_,history=fit(ts)
                child=equation(base,ts,w,True)
                loss,bad,err=measure_dev(child)
                trials.append(dict(iterations=history,expr=t,gain=strength,op=op,loss=loss,clips=bad,coef=w.tolist(),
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

if __name__=='__main__':
    start=time.monotonic()
    original=experiment.search
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp));compile_replay(Path(tmp))
        experiment.search=search
        try:rows=experiment.training()
        finally:experiment.search=original
        write(ROOTDIR/'results/refit.json',dict(rows=rows,code=sha(ROOTDIR/'reweight.py'),
              source=sha(ROOTDIR/'results/lock.json'),seconds=time.monotonic()-start))
