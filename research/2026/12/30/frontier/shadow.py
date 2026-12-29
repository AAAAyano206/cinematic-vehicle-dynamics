from closed import *
from route import fit_rule,decide
SHADOW=('learn','cut','reset','local','timed','static','direct','random')
swpath=HERE.parent/'2026-12-30-switching/results/lock.json'
sw=read(swpath)['rows']['21']
psi0=sw['programs'][sw['deployed']['learn1']]
psi_inputs=read(lab.F/'results/lock.json')['rows']['21']
hz=4800

def design_samples(x):
    pilot=roll(psi0,x)[0]
    rng=np.random.default_rng(90417)
    chosen=[];random=[]
    c,w=psi0['terms'][0]
    for q,v in zip(pilot['q'],pilot['v']):
        # Design by pilot positions, not by noiseless labels.
        pool=np.flatnonzero(q[:-1]<-.002)
        assert len(pool)>16
        r=(q[pool]-c)/w
        t=np.tanh(r)
        X=np.column_stack([np.ones(len(pool)),v[pool],t,1-t*t,r*(1-t*t)])
        inv=np.eye(5)*1e4
        selected=[]
        for _ in range(8):
            score=(X@inv*X).sum(1);score[selected]=-1
            k=int(score.argmax());selected.append(k)
            a=inv@X[k]
            inv-=np.outer(a,a)/(1+X[k]@a)
        chosen.append(pool[selected])
        random.append(rng.choice(pool,8,replace=False))
    return np.array([chosen,random]),rng.normal(0,.4,(len(x),8))

def sample(ref,t,noise):
    i=np.arange(len(t))[:,None]
    q=ref['q'][i,t];v=ref['v'][i,t]
    # Remove measured contact force even if a pilot-selected point is loaded.
    acc=(ref['v'][i,t+1]-v)*hz-psi0['beta']*ref['f'][i,t]
    return np.stack([q,v,acc+noise],-1)

def profile(z,theta):
    c,w=theta
    X=np.column_stack([np.ones(len(z)),z[:,1],np.tanh((z[:,0]-c)/w)])
    coef=np.linalg.lstsq(X,z[:,2],rcond=1e-9)[0]
    return coef,float(np.linalg.norm(z[:,2]-X@coef))

def search(z,jitter):
    center,width=psi0['terms'][0]
    dc=width*2;dw=.95
    path=[]
    for j in range(4):
        options=[]
        for c in center+dc*(np.linspace(-1,1,11)+jitter[0]):
            for w in width*np.exp(dw*(np.linspace(-1,1,11)+jitter[1])):
                coef,e=profile(z,(c,w))
                options.append((e,float(c),float(w),coef.tolist()))
        e,center,width,weights=min(options)
        path.append([e,center,width])
        dc*=.2;dw*=.2
    return dict(psi0,terms=[[center,width]],weights=weights),path

def point(m):
    return np.array(m['terms'][0])

def move(m,z,step):
    t=point(m)
    u=t+step
    u[1]=np.clip(u[1],.002,.16)
    # Preserve the anchor, adjusting only the change in the fitted linear coefficients.
    diff=profile(z,u)[0]-profile(z,t)[0]
    return dict(m,terms=[u.tolist()],weights=(m['weights']+diff).tolist())

def train(rule):
    x,val=np.array(psi_inputs['x']),np.array(psi_inputs['validation'])
    indices,noise=design_samples(x)
    trace=lab.rig().trace
    ref=trace('psi',x,hz)
    observed=[sample(ref,t,noise) for t in indices]
    truth=trace('psi',val,hz)
    archive={};traces={};cost={};per={};logs=[]
    def run0(m):
        h=digest(m)
        a,bad,_=roll(m,val)
        archive[h]=m;traces[h]=a;per[h]=scores(a,truth)
        cost[h]=float((per[h]/[.1,1.,1000.,1.,10.]).mean())+bad*1e6
        return h,bad
    start,_=run0(psi0)
    assert start==sw['deployed']['learn1']
    heads={s:start for s in SHADOW};deploy={'prior':start}
    for g in range(3):
        parent=heads['learn']
        for arm in SHADOW:
            initial=start if arm=='reset' else heads[arm] if arm in ('local','random') else parent
            inc=heads[arm] if arm=='reset' else initial
            begin=8*g if arm in ('cut','local','reset','random','direct') else 0
            z=observed[int(arm=='random')][begin:8*(g+1)].reshape(-1,3)
            jitter=np.random.default_rng(14810+g).uniform(-.09,.09,2) if arm=='reset' else np.zeros(2)
            center,path=search(z,jitter)
            if arm=='direct':center=archive[initial]
            trials=[]
            def test(m,origin):
                h,bad=run0(m)
                delta=per[h]-per[inc]
                trials.append(dict(h=h,over=bad,origin=origin,rows=np.flatnonzero((delta>0).any(1)).tolist()))
                return h
            h=test(center,'center')
            dist=float(np.linalg.norm(point(center)-point(archive[initial])))
            feat=[float(np.log(cost[h])),float(np.log(cost[initial])),
                  float(np.log(cost[h]/cost[initial])),float(np.log(max(dist,1e-18)))]
            choose=(feat[rule['index']]-rule['threshold'])*rule['sign']>0
            if arm=='timed':choose=g>0
            if arm=='static':choose=False
            if arm=='direct':choose=True
            anchor=initial if choose else h
            m=archive[anchor]
            eps=np.maximum(abs(point(m)),.01)*1e-5
            hs=[test(move(m,z,d),k)for d,k in zip(np.diag(eps),('center shift','width shift'))]
            options=directions([traces[a]for a in [anchor,*hs]],truth,eps)
            for option in options[:3]:test(move(m,z,option['step']),option['fields'])
            allowed=[t['h']for t in trials if not t['over']and not t['rows']]
            win=min([inc]+allowed,key=cost.get)
            heads[arm]=deploy[arm+str(g+1)]=win
            logs.append(dict(arm=arm,g=g+1,parent=initial,incumbent=inc,begin=begin,samples=len(z),
                             path=path,features=feat,parent_center=choose,options=options,trials=trials,winner=win))
    return dict(base=psi_inputs['base'],programs=archive,cost=cost,deployed=deploy,runs=logs,
                errors={h:e.tolist()for h,e in per.items()}),dict(indices=indices.tolist(),noise=noise.tolist(),
                measurements=[a.tolist()for a in observed])

if __name__=='__main__':
    assert not (RESULT/'shadow.json').exists()
    st=time.monotonic()
    rule=fit_rule(read(RESULT/'lock.json')['rows'],'psi')
    assert rule['rule']['index']==1
    record,obs=train(rule['rule'])
    write(RESULT/'shadow.json',dict(rows={'21':record},observations=obs,rule=rule,code=sha(HERE/'shadow.py'),
         parent=sha(RESULT/'lock.json'),start=sha(swpath),seconds=time.monotonic()-st))
    print(read(RESULT/'shadow.json')['seconds'],rule['rule'])
    for name in SHADOW:
        print(name,[(a['parent_center'],round(record['cost'][a['winner']],8)) for a in record['runs'] if a['arm']==name])
