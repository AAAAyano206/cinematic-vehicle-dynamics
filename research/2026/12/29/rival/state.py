"""Induce causal feature registers. Never read current-step answers in a rollout."""
from runtime import *
import runtime,invent
from invent import node,readout,metrics_target,compute
sys.path.append(str(ROOT/'extension'))
from discover import solve,times,residual
common.pack=runtime.pack

def training(x,s):
    data=invent.rows(x,s)
    q=s['q'][:,:-1];v=s['v'][:,:-1];f=s['f']
    signals=[q/.1,v*.1,np.maximum(0,q/.1),np.maximum(0,-q/.1),abs(v*.1),
             f/10000.,(q>0).astype(float),np.maximum(0,v*.1),np.maximum(0,-v*.1)]
    gates=[1.,q>0,q<=0,v<=0]
    phase=np.where(q>0,np.where(v>0,0,1),np.where(v<0,2,3))
    indices=[]
    for stage,(X,y) in enumerate(data):
        i,k=np.where(phase==stage)
        if len(k)>2600:
            subset=np.random.default_rng(971+stage).choice(len(i),2600,replace=False)
            i,k=i[subset],k[subset]
        ensure(np.allclose(X[:,1],q[i,k]/.1),'alignment')
        indices.append((i,k))
    # Sample causal exponential convolutions in batch via zero-padded FFT.
    # No wrap-around. The zero-lag coefficient is zero.
    cache={}
    def history(registers):
        key=tuple(registers)
        if key in cache:return cache[key]
        if not key:return []
        prev=history(key[:-1]);j,rate,g,w=key[-1]
        source=((signals+prev)[j]+w[0]*signals[0]+w[1]*signals[1]+w[2]*signals[5])*gates[g]
        kernel=np.r_[0.,rate*(1.-rate)**np.arange(1535)]
        signal=np.fft.irfft(np.fft.rfft(source,3072)*np.fft.rfft(kernel,3072),3072)[:,:1536]
        signal[:,0]=0.
        cache[key]=prev+[signal]
        return cache[key]
    def design(j,registers):
        X,y=data[j];i,k=indices[j]
        return np.column_stack([X,*[h[i,k]for h in history(registers)]]),y
    return design,signals,gates,indices

def research(x,s,modes,short=False):
    original,_=invent.research(x,s)
    base=original['first']
    train=np.arange(48)%4!=3
    design,signals,gates,indices=training(x[train],{k:a[train]for k,a in s.items()})
    xt=x[~train]
    truth=readout({k:a[~train]for k,a in s.items()},4800)
    cache={}
    def score(p):
        k=digest(p)
        if k not in cache:cache[k]=invent.evaluate(p,xt,truth)
        return cache[k]
    def stable(program):
        # Synthetic coordinate boundary checks use no labels or query inputs.
        corner=np.array([[a,b,e]for a in (.68,1.,1.32)for b in (.68,1.,1.32)
                         for e in (.1,.33,.65,.97)])
        return rollout(program,corner)[1]==0
    def accept(a,b):
        return bool(not a['bad'] and a['loss']<b['loss'] and
         (b['bad'] or (a['tail']<=b['tail'] and np.all(np.array(a['miss'])<=b['miss'])
         and np.all(np.array(a['mean'])<=np.array(b['mean'])+1.e-10))))
    def propose(j,p,instructions,generation,cut):
        regs=p.get('memory',[])
        X,y=design(j,regs)
        if len(X)<30:return []
        i,k=indices[j]
        err=residual((X,y),p)
        # Infer time scale by identifying how long each residual keeps its sign.
        order=np.lexsort((k,i));ii=i[order];kk=k[order]
        z=err[order,np.argmax(np.std(err,0))]
        breaks=np.r_[0,np.flatnonzero((np.diff(ii)!=0)|(np.diff(kk)!=1)|(np.diff(np.sign(z))!=0))+1,len(i)]
        span=kk[breaks[1:]-1]-kk[breaks[:-1]]+1
        tau=float(max(2,np.average(span,weights=span)))
        # Estimate which causal lag, source and gate predict the unexplained force.
        matrix=np.column_stack([np.ones(len(i)),X[:,1:6]])
        options=[]
        for lag in np.unique(np.clip(np.rint(tau*np.array([.25,1,3])*generation).astype(int),1,1000)):
            prev=np.maximum(k-lag,0)
            V=np.column_stack([s[i,prev]for s in signals])
            V[k<lag]=0
            for gate,m in enumerate(gates):
                U=V if gate==0 else V*m[i,prev,None]
                U=U-U.mean(0)
                power=np.linalg.norm(U.T@err,axis=1)/(np.linalg.norm(U,axis=0)+1.e-8)
                b=int(np.argmax(power))
                options.append((float(power[b]),b,float(lag),gate))
        options.sort(reverse=True)
        result=[]
        for sidx in range(6):
            strength,source,width,gate=options[sidx%len(options)]
            rule=instructions[sidx%len(instructions)] if instructions else None
            if rule:
                width=np.sqrt(width*rule['width'])*rule['ratio']
                if sidx%2:gate=rule['gate']
                if sidx%3==1:source=rule['input']
                if sidx%3==2 and regs and not cut:source=8+len(regs)
            rate=float(-np.expm1(-1./max(1.,width)))
            prefix=[] if cut else regs
            w=np.zeros(3)
            if modes:
                # Map unexplained derivatives onto experimentally observed directions.
                basis=np.array([m['coeff']for m in modes])
                responses=np.column_stack([a[i,k]for a in (signals[0],signals[1],signals[5])])@basis.T
                weight=np.linalg.norm(responses.T@err,axis=1)/(np.linalg.norm(responses,axis=0)+1e-8)
                direction=int(np.argsort(-weight)[sidx%3])
                w=basis[direction]
                rate=float(np.sqrt(rate*(1-modes[direction]['pole'])))
                if rule:
                    correction=np.zeros_like(w)
                    for keys,c in rule['derived']:
                        for u,key in enumerate(keys):
                            correction[key]+=c*np.prod([w[d]for v,d in enumerate(keys)if v!=u])
                    w=w+np.array(rule['projection'])*rule['ratio']+correction
                    w=w/(np.linalg.norm(w)+1e-9)
            reg=prefix+[(source,rate,gate,tuple(w.tolist()))]
            new,_=design(j,reg)
            feature=new[:,-1]
            interact=matrix*feature[:,None]
            gain=np.linalg.norm(interact.T@err,axis=1)/(np.linalg.norm(interact,axis=0)+1.e-9)
            mods=np.argsort(-gain).tolist()[:1+sidx%3]
            result.append(dict(memory=reg,mod=mods,input=source,width=float(width),gate=gate,
                               scale=tau,strength=strength))
        return result
    def synthesize(pool,tests,old,fields):
        # Learn a sparse utility expression from executed trials. Its derivative
        # becomes a new input transform. No derivative of query loss is used.
        W=np.array([r['memory'][-1][-1]for r in pool])
        y=np.array([min((old['mean'][k]-t['score']['mean'][k])/(old['mean'][k]+1.e-7)
                        for k in fields) for t in tests])
        err=np.clip(y,-1,1);err-=err.mean()
        terms={(j,):W[:,j]for j in range(3)}
        code=[]
        for step in range(3):
            if np.linalg.norm(err)<1.e-8:break
            def utility(key):
                v=terms[key]-terms[key].mean()
                return abs(v@err)/(np.linalg.norm(v)+1.e-6)
            key=max(terms,key=utility)
            v=terms[key]-terms[key].mean()
            weight=float(v@err/(v@v+1.e-3))
            code.append((key,weight))
            err-=weight*v
            for j in range(3):terms[tuple(sorted(key+(j,)))]=terms[key]*W[:,j]
        return code

    def cycle(parent,commands,g,mode):
        old=score(parent)
        cut=mode.startswith('cut')
        pool=[propose(j,p,cmd,g,cut)for j,(p,cmd)in enumerate(zip(parent,commands))]
        tests=[]
        for a in range(6):
            program=[]
            for j,rules in enumerate(pool):
                p=base[j] if cut else parent[j]
                if not rules:
                    program.append(p);continue
                rule=rules[a];reg=rule['memory'];sym=9+len(reg)
                terms=p['terms']+[sym]+[times(sym,t)for t in rule['mod']]
                program.append(dict(solve(design(j,reg),terms),memory=reg))
            tests.append(dict(slot=a,program=program,score=score(program)))
        best=min(tests,key=lambda a:a['score']['loss'])
        # Test every combination of phase replacements on the same held support.
        choices=[]
        for mask in range(1,16):
            item=[best['program'][j] if mask&(1<<j) else parent[j]for j in range(4)]
            val=score(item)
            choices.append((mask,val,item,accept(val,old)))
        for t in tests:choices.append((16+t['slot'],t['score'],t['program'],accept(t['score'],old)))
        win=min([o for o in choices if o[3]]or[(0,old,parent,True)],key=lambda t:t[1]['loss'])
        # Induce a new proposal policy linking successful registers in DIFFERENT phases.
        # Only physical support errors can change direction, time scale and gate.
        rejected=[]
        for option in sorted([o for o in choices if o[3]],key=lambda t:t[1]['loss']):
            if stable(option[2]):
                win=option
                break
            rejected.append(option[0])
        else:win=(0,old,parent,True)
        editor=[]
        for j,rules in enumerate(pool):
            ops=[]
            if rules:
                fields=((0,1),(2,3),(4,5),(4,5))[j]
                quality=lambda t:max(t['score']['mean'][k]/(old['mean'][k]+1.e-9)for k in fields)
                order=sorted(tests,key=quality)
                for t in order[:3]:
                    a=t['slot'];rule=rules[a]
                    sources=[(i,p[a])for i,p in enumerate(pool) if p]
                    i,other=max(sources,key=lambda x:x[1]['strength'] if x[0]!=j else -1)
                    ops.append(dict(input=other['input']%9,gate=rule['gate'],width=rule['width'],
                         ratio=float(np.clip(np.sqrt(other['scale']/rule['scale']),.25,4)),
                         derived=synthesize(rules,tests,old,fields),projection=other["memory"][-1][-1],donor=i,source_slot=a,quality=float(quality(t))))
            editor.append(ops)
        return dict(result=win[1],guarded=win[2],decision=win[0],corner_rejections=rejected,prior=old,trials=tests,pool=pool,
                interventions=[(o[0],o[1],o[3])for o in choices],editor=commands,
                raw=best['program'],rewritten=editor)
    empty=[[]for _ in base]
    log={'first':cycle(base,empty,1,'first')}
    methods=dict(start=base,first=log['first']['guarded'])
    for g,pr,now,suf in [(2,'first','second',''),(3,'second','third','3')]:
        for key in [now,'cut'+suf,'frozen'+suf,'restart'+suf]:
            if short and key!=now:continue
            p=base if key.startswith('restart')else methods[pr]
            cmd=empty if key.startswith(('frozen','restart'))else log[pr]['rewritten']
            log[key]=cycle(p,cmd,g,key)
            methods[key]=log[key]['guarded']
        methods['raw'+suf]=log[now]['raw']
        for j in range(4):
            branch=methods[now].copy();branch[j]=methods[pr][j]
            methods[f'remove{j}g{g}']=branch
    if short:return methods,log
    log['clean']=[cycle(base,empty,g,'clean')for g in (4,5,6)]
    for end,k in [(2,'clean'),(3,'clean3')]:
        methods[k]=min(log['clean'][:end],key=lambda a:a['result']['loss'])['guarded']
    methods.update(old1=original['first'],old2=original['second'])
    return methods,log
