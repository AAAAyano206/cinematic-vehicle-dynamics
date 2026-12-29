from observe import *

def bootstrap(now,seed):
    p,y=now.T
    def fit(t):
        w=base['powers'][0]
        for _ in range(5):
            z=np.sin(p*w)
            b=z@t/(z@z)
            jac=p*b*np.cos(p*w)
            jac-=z*(z@jac)/(z@z)
            w+=jac@(t-z*b)/(jac@jac)
        z=np.sin(p*w)
        return float(w),z*(z@t/(z@z))
    freq,fitted=fit(y)
    residual=y-fitted
    residual-=residual.mean()
    draws=np.random.default_rng(seed).choice(residual,(100,len(y)))
    estimates=[fit(fitted+v)[0] for v in draws]
    return dict(freq=freq,estimates=estimates,sd=float(np.std(estimates,ddof=1)))

def run():
    first=read(B/'lock.json')
    for r in first['rows'].values():
        m=r[key]
        assert m['cost'][m['deployed']['learn3']]>m['cost'][m['deployed']['random3']]
    val=np.array(flight['validation'])
    truth=plant().trace(task,val,HZ)
    batches=[]
    for seed in range(89100,89108):
        d=dict(first['data'],noise=np.repeat(np.random.default_rng(seed).normal(0,.4,(24,2)),2,axis=0).tolist())
        batch=dict(seed=seed,rows={},boot={})
        for scenario in ('clean','drift'):
            drift=scenario=='drift'
            batch['rows'][scenario]=train(d,drift,val,truth)
            batch['boot'][scenario]=[bootstrap(points(d,0,flag,drift),seed+1000)for flag in (False,True)]
        batches.append(batch)
    return batches

if __name__=='__main__':
    assert not (B/'repeat.json').exists()
    start=time.monotonic()
    batches=run()
    write(B/'repeat.json',dict(batches=batches,seconds=time.monotonic()-start,parent=sha(B/'lock.json'),code=sha(W/'repeat.py')))
    print(read(B/'repeat.json')['seconds'])
