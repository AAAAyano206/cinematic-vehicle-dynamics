from method import *
def extrapolate(samples,base,extent,p,y):
    nearest=sorted(samples,key=lambda t:abs(t[0]-base))[:6]
    if len(nearest)<6:return [],dict(reason='cold')
    u,v=np.array(nearest).T
    width=np.ptp(u)
    if width<1e-10 or min(v)<=0:return [],dict(reason='flat')
    z=(u-base)/width
    options=[]
    for power in (1,2,.5):
        for degree in (2,3):
            X=np.vander(z,degree+1)
            fits=[]
            for i in range(6):
                use=np.arange(6)!=i
                w=np.linalg.lstsq(X[use],v[use]**power,rcond=1e-10)[0]
                fits.append(max(0,float(X[i]@w))**(1/power))
            w=np.linalg.lstsq(X,v**power,rcond=1e-10)[0]
            options.append(dict(power=power,degree=degree,error=float(np.mean(abs(v-fits))),coef=w.tolist()))
    chosen=min(options,key=lambda t:t['error'])
    w=chosen['coef']
    roots=[float(r.real)for r in np.roots(w)if abs(r.imag)<1e-8]
    roots+=[float(r.real)for r in np.roots(np.polyder(w))if abs(r.imag)<1e-8 and np.polyval(np.polyder(w,2),r.real)>0]
    feasible=[base+width*r for r in roots if abs(width*r)<=2*extent and abs(r)>1e-10]
    diag=dict(nearest=nearest,options=options,chosen=chosen,feasible=feasible)
    if not feasible:return [],diag
    candidate=min(feasible,key=lambda f:np.linalg.norm(y-np.sin(p*f)*(np.sin(p*f)@y/(np.sin(p*f)@np.sin(p*f)))))
    return [float(candidate+offset*extent)for offset in (-.015,0.,.015)],diag

def experiment():
    first=read(SAVE/'lock.json')
    prev=first['rows'][key]
    overlap=[]
    for i in range(3):
        a,b=prev['runs'][4*i:4*i+2]
        assert a['winner']==b['winner']
        overlap.append(len({t['k']for t in a['trials']}&{t['k']for t in b['trials']}))
    assert sum(overlap)>16.2
    x,val=np.array(flight['x']),np.array(flight['validation'])
    trace=plant().trace
    _,p,y=build(x,trace(task,x,HZ),read(OUT/'lock.json')['curves'][0])
    truth=trace(task,val,HZ)
    root=prev['deployed']['prior']
    archive={root:prev['programs'][root]};cost={root:prev['cost'][root]}
    parent=reset=legacy=root
    deploy={'prior':root};logs=[];history=[];scale=1.
    for g in range(1,4):
        for arm in ('learn','cut','reset','legacy','local'):
            start={'reset':root,'legacy':legacy}.get(arm,parent)
            seed=33200+g+(100 if arm=='reset' else 0)
            pool=makepool(archive[start],p,y,seed)
            base=archive[start]['powers'][0]
            frequencies=[t['m']['powers'][0] for t in pool]
            order=np.argsort([t['x'][0]for t in pool])
            diag={}
            if arm=='legacy':
                order=np.argsort([abs(t['x'][1]+1-scale)for t in pool])
            if arm in ('learn','local'):
                samples=history if arm=='learn' else [(frequencies[i],float(np.exp(pool[i]['x'][0])))for i in order[:6]]
                new,diag=extrapolate(samples,base,max(abs(np.array(frequencies)-base)),p,y)
                for f in new:
                    col=np.sin(p*f)
                    m=dict(archive[start],powers=[f],weights=[float(col@y/(col@col))])
                    pool.append(dict(m=m))
                if new:order=np.r_[order[:3],np.arange(72,75)]
            trials=[]
            for i in order[:6]:
                m=pool[i]['m'];h=digest(m)
                a,bad,_=roll(m,val)
                cost[h]=float((scores(a,truth)/[.1,1.,1000.,1.,10.]).mean())+1e6*bad
                archive[h]=m
                trials.append(dict(k=h,i=int(i)))
                if arm=='learn':history.append((m['powers'][0],cost[h]))
            winner=min([reset if arm=='reset' else start]+[t['k']for t in trials],key=cost.get)
            deploy[arm+str(g)]=winner
            if arm=='reset':reset=winner
            if arm=='legacy':
                scale=next((pool[t['i']]['x'][1]+1 for t in trials if t['k']==winner),scale*.5)
                legacy=winner
            logs.append(dict(arm=arm,g=g,parent=start,seed=seed,diag=diag,pool=pool,trials=trials,winner=winner))
        parent=deploy['learn'+str(g)]
    fixed=first['rows']['21']
    fixed['deployed']={k:fixed['deployed']['prior']for k in deploy}
    return dict(overlap=overlap,rows={key:dict(base=prev['base'],deployed=deploy,programs=archive,
        cost=cost,runs=logs),'21':fixed})
if __name__=='__main__':
    assert not (SAVE/'expand.json').exists()
    start=time.monotonic()
    result=experiment()
    result.update(seconds=time.monotonic()-start,code=sha(WORK/'expand.py'),parent=sha(SAVE/'lock.json'))
    write(SAVE/'expand.json',result)
    print(result['seconds'])
    r=result['rows'][key]
    for row in r['runs']:print(row['arm'],row['g'],len(row['pool']),r['cost'][row['winner']])
