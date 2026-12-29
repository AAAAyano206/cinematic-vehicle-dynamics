import runpy
from pathlib import Path
env=runpy.run_path(str(Path(__file__).with_name('learn.py')))
globals().update({k:v for k,v in env.items() if not k.startswith('__')})

def adapt():
    prev=read(OUT/'lock.json')
    r=prev['rows'][key]
    def cost0(tag):return r['cost'][r['deployed'][tag]]
    losses=[g for g in '123' if cost0('cut'+g)<cost0('learn'+g)]
    assert losses
    x,val=np.array(flight['x']),np.array(flight['validation'])
    trace=plant().trace
    _,p,y=build(x,trace(task,x,HZ),prev['curves'][0])
    truth=trace(task,val,HZ)
    root=r['deployed']['prior']
    models0={root:r['programs'][root]}
    costs={root:r['cost'][root]}
    parent=reset=root
    deploy={'prior':root};logs=[];scale=1.
    for gen in range(1,4):
        for arm in ('learn','cut','reset'):
            base=root if arm=='reset' else parent
            m=models0[base]
            w,=m['powers'];b,=m['weights']
            z=np.sin(p*w);res=y-z*b
            jac=b*p*np.cos(p*w)
            jac-=z*(z@jac)/(z@z)
            step=float((jac@res)/(jac@jac))
            level=scale if arm=='learn' else 1.
            seed=77500+gen+100*(arm=='reset')
            tries=[]
            for factor in level*np.random.default_rng(seed).uniform(.55,1.35,6):
                frequency=float(w+step*factor)
                col=np.sin(p*frequency)
                child=dict(m,powers=[frequency],weights=[float(col@y/(col@col))])
                h=digest(child);models0[h]=child
                a,bad,_=roll(child,val)
                costs[h]=float((scores(a,truth)/[.1,1.,1000.,1.,10.]).mean())+bad*1e6
                tries.append(dict(k=h,factor=float(factor)))
            win=min([reset if arm=='reset' else base]+[t['k']for t in tries],key=costs.get)
            deploy[arm+str(gen)]=win
            logs.append(dict(arm=arm,parent=base,seed=seed,g=gen,level=level,step=step,trials=tries,winner=win))
            if arm=='learn':scale=next((t['factor']for t in tries if t['k']==win),level*.5)
            if arm=='reset':reset=win
        parent=deploy['learn'+str(gen)]
    fixed=prev['rows']['21']
    fixed['deployed']={k:fixed['deployed'][k]for k in deploy}
    return dict(rows={key:dict(base=r['base'],programs=models0,cost=costs,runs=logs,deployed=deploy),'21':fixed},trigger=losses)

if __name__=='__main__':
    assert not (OUT/'phase.json').exists()
    start=time.monotonic()
    result=adapt()
    result.update(code=sha(HERE0/'phase.py'),parent=sha(OUT/'lock.json'),seconds=time.monotonic()-start)
    write(OUT/'phase.json',result)
    r=result['rows'][key]
    print(result['seconds'],result['trigger'])
    for tag,h in r['deployed'].items():print(tag,r['cost'][h],r['programs'][h]['powers'])
