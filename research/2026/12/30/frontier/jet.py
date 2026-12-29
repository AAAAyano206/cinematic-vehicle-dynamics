"""Piecewise forward sensitivities through contact and delay. No derivative of event times."""
from shadow import *

def vector(m):
    return np.array([*m['weights'],*m['terms'][0]])

def fromvector(m,w):
    assert w[4]>0 and np.isfinite(w).all()
    return dict(m,weights=w[:3].tolist(),terms=[w[3:].tolist()])

def jet(m,x):
    assert m['gate']=='force' and len(m['terms'])==1
    n=len(x);steps=1536
    q=np.zeros((n,steps+1));v=np.zeros_like(q);v[:,0]=10*x[:,2]
    f=np.empty((n,steps))
    dq=np.zeros((*q.shape,5));dv=np.zeros_like(dq);df=np.zeros((*f.shape,5))
    mem=np.zeros((m['d'],n));dmem=np.zeros((*mem.shape,5))
    a,b=x[:,:2].T
    c,e,h,g=m['force']
    w0,w1,w2,center,width=vector(m)
    for k in range(steps):
        p=q[:,k];s=v[:,k];z=mem[k%len(mem)]
        dp=dq[:,k];ds=dv[:,k];dz=dmem[k%len(mem)]
        force=np.where(p>0,np.maximum(0,a*p*(c+e*p)+b*(h*s+g*z)),0.)
        f[:,k]=force
        loaded=force>0
        df[:,k]=np.where(loaded[:,None],(a*(c+2*e*p))[:,None]*dp+b[:,None]*(h*ds+g*dz),0.)
        z[:]=np.where(loaded,s+m['on']*z,m['off']*z)
        dz[:]=np.where(loaded[:,None],ds+m['on']*dz,m['off']*dz)
        u=(p-center)/width
        t=np.tanh(u)
        acc=w0+w1*s+m['beta']*force
        acc+=w2*t
        slope=w2*(1.-t*t)/width
        da=w1*ds+m['beta']*df[:,k]+slope[:,None]*dp
        da[:,0]+=1;da[:,1]+=s;da[:,2]+=t;da[:,3]-=slope;da[:,4]-=slope*u
        v[:,k+1]=s+acc/hz
        q[:,k+1]=p+v[:,k+1]/hz
        dv[:,k+1]=ds+da/hz
        dq[:,k+1]=dp+dv[:,k+1]/hz
    return dict(q=q,v=v,f=f),dict(q=dq,v=dv,f=df)

def check_grad(m,x):
    a,J=jet(m,x)
    other=roll(m,x)[0]
    assert all(np.array_equal(a[k],other[k])for k in a)
    w=vector(m);checks=[]
    for scale in (1e-6,1e-3):
        for i in range(5):
            eps=max(abs(w[i]),.01)*scale
            shift=np.eye(5)[i]*eps
            pos,neg=[roll(fromvector(m,w+step),x)[0]for step in (shift,-shift)]
            cross=np.any(((pos['f']>0)!=(a['f']>0))|((neg['f']>0)!=(a['f']>0)),1)
            errors={}
            for k in FIELDS:
                fd=(pos[k]-neg[k])/(2*eps)
                errors[k]=(np.linalg.norm(fd-J[k][:,:,i],axis=1)/np.maximum(1e-12,np.linalg.norm(fd,axis=1))).tolist()
            checks.append(dict(i=i,scale=scale,cross=cross.tolist(),errors=errors))
    return checks

def choices(m,truth,a,J):
    # Per-trajectory quadratic forms predict three channels, not the final gate.
    scales=np.array([30.,1.,40.,.05,.02])
    mats=[]
    for k,unit in FIELDS.items():
        H=np.concatenate([J[k]*scales,(a[k]-truth[k])[:,:,None]],axis=2)/unit
        mats.append(H.transpose(0,2,1)@H/H.shape[1])
    M=np.stack(mats);total=M.mean(1)
    old=M[:,:,-1,-1]
    specs=[];steps=[]
    for channels in range(1,8):
        A=sum(total[j]for j in range(3)if channels&(1<<j))
        for mask in range(1,32):
            cols=[j for j in range(5)if mask&(1<<j)]
            block=A[np.ix_(cols,cols)]
            delta=np.zeros(5)
            delta[cols]=np.linalg.lstsq(block,-A[cols,5],rcond=1e-10)[0]
            gain=min(1.,.5/max(1e-15,max(abs(delta))))
            if delta[4]<0:gain=min(gain,-.5*vector(m)[4]/(delta[4]*scales[4]))
            steps.append(delta*gain);specs.append((channels,mask))
    Z=np.column_stack([steps,np.ones(len(steps))])
    losses=np.maximum(0,np.einsum('ti,abij,tj->tab',Z,M,Z))
    harms=(losses>old).any(1).sum(1)
    mean=np.sqrt(losses).mean((1,2))
    order=np.lexsort((mean,harms))
    ranked=[];seen=set()
    for i in order:
        new=vector(m)+steps[i]*scales
        model0=fromvector(m,new);h=digest(model0)
        if h in seen:continue
        seen.add(h)
        ranked.append(dict(channels=specs[i][0],mask=specs[i][1],params=new.tolist(),
                           harm=int(harms[i]),pred=float(mean[i])))
    assert len(ranked)>=5
    return ranked[:5],len(ranked)

def train_jet(prev):
    rule=prev['rule']['rule']
    assert rule['index']==1
    history=prev['rows']['21']['runs']
    assert all(t['parent_center'] and t['winner']==t['parent'] for t in history if t['arm']=='learn'and t['g']>1)
    observed=np.array(prev['observations']['measurements'])
    val=np.array(psi_inputs['validation'])
    truth=lab.rig().trace('psi',val,hz)
    original=prev['rows']['21']
    start=original['deployed']['prior']
    archive={start:psi0};cost={start:original['cost'][start]};per={start:np.array(original['errors'][start])}
    logs=[];heads={s:start for s in SHADOW};deploy={'prior':start}
    for g in range(3):
        parent=heads['learn']
        for arm in SHADOW:
            initial=start if arm=='reset' else heads[arm] if arm in ('local','random') else parent
            inc=heads[arm] if arm=='reset' else initial
            begin=8*g if arm in ('cut','local','reset','random','direct') else 0
            z=observed[int(arm=='random')][begin:8*(g+1)].reshape(-1,3)
            choose=(np.log(cost[initial])-rule['threshold'])*rule['sign']>0
            if arm=='timed':choose=g>0
            if arm=='static':choose=False
            if arm=='direct':choose=True
            jitter=np.random.default_rng(14810+g).uniform(-.09,.09,2) if arm=='reset' else np.zeros(2)
            m=archive[initial] if choose else search(z,jitter)[0]
            trials=[]
            def record(child,a,why):
                h=digest(child);archive[h]=child
                acc=abs(np.diff(a['v'],axis=1)*hz)
                assert np.isfinite(acc+a['f']).all()
                bad=int(((acc>1e5)|(a['f']>1e6)).any(1).sum())
                per[h]=scores(a,truth)
                cost[h]=float((per[h]/[.1,1.,1000.,1.,10.]).mean())+bad*1e6
                trials.append(dict(h=h,over=bad,origin=why,rows=np.flatnonzero((per[h]>per[inc]).any(1)).tolist()))
            a,J=jet(m,val)
            record(m,a,'center')
            options,count=choices(m,truth,a,J)
            for opt in options:
                child=fromvector(m,np.array(opt['params']))
                record(child,roll(child,val)[0],'jet')
            allowed=[t['h']for t in trials if not t['over']and not t['rows']]
            win=min([inc]+allowed,key=cost.get)
            heads[arm]=deploy[arm+str(g+1)]=win
            logs.append(dict(arm=arm,g=g+1,parent=initial,incumbent=inc,parent_center=bool(choose),
                             trials=trials,winner=win,options=options,distinct=count))
    return dict(base=psi_inputs['base'],programs=archive,cost=cost,deployed=deploy,runs=logs,
        errors={h:e.tolist()for h,e in per.items()})

if __name__=='__main__':
    assert not (RESULT/'jet.json').exists()
    start0=time.monotonic()
    previous=read(RESULT/'shadow.json')
    checks=check_grad(psi0,np.array(psi_inputs['validation']))
    for scale in (1e-6,1e-3):
        items=[item for item in checks if item['scale']==scale]
        safe=[v for item in items for channel in item['errors'].values()for v,s in zip(channel,item['cross'])if not s]
        print(scale,sum(sum(item['cross'])for item in items),max(safe))
    r=train_jet(previous)
    write(RESULT/'jet.json',dict(rows={'21':r},checks=checks,code=sha(HERE/'jet.py'),
        parent=sha(RESULT/'shadow.json'),seconds=time.monotonic()-start0))
    print(read(RESULT/'jet.json')['seconds'])
    for arm in SHADOW:
        print(arm,[round(r['cost'][t['winner']],10)for t in r['runs']if t['arm']==arm])
