from selectors0 import *

def trigger0():
    d=read(DEST/'eval.json')
    return all(np.mean(np.array(t['local']['errors'])[:,2])<np.mean(np.array(t['random']['errors'])[:,2])
               and np.any(np.array(t['local']['errors'])>t['random']['errors'])
               for cases0 in d['extra']['tests'].values() for t in cases0.values())

def rewrite():
    src0=inspect.getsource(train)
    pattern="            winner=min([heads[arm] if arm=='reset' else start]+trials,key=cost.get)"
    assert src0.count(pattern)==1
    src0=src0.replace('    archive=',"    per={root:scores(roll(base,val)[0],truth)}\n    archive=")
    src0=src0.replace('                trials.append(h)','                per[h]=scores(a,truth)\n                trials.append(h)')
    src0=src0.replace(pattern,'''            incumbent=heads[arm] if arm=='reset' else start
            admissible=[h for h in trials if np.all(per[h]<=per[incumbent]) and cost[h]<1e6]
            winner=min([incumbent]+admissible,key=cost.get)
            diag.update(incumbent=incumbent,admissible=admissible,
                        regressions=[int((per[h]>per[incumbent]).any(1).sum()) for h in trials])''')
    scope=dict(train.__globals__,vote=vote0,propose=propose0)
    exec(src0,scope)
    protected=scope['train']
    plain_scope=dict(train.__globals__,vote=vote0,propose=propose0)
    exec(inspect.getsource(train),plain_scope)
    for f in (plain_scope['train'],protected):
        assert f.__globals__['propose'] is propose0 and f.__globals__['vote'] is vote0
    return plain_scope['train'],protected,src0

def sensitivity(data):
    out=[]
    for seed in range(78101,78109):
        noise=np.repeat(np.random.default_rng(seed).normal(0,.4,(24,2)),2,axis=0)
        results={}
        for name,d in data.items():
            p=np.array(d['p']);y=np.array(d['acc'])+noise
            results[name]=[[fit0(p[i::2][s:s+8].ravel(),y[i::2][s:s+8].ravel())[0]
                            for s in (0,8,16)]for i in (0,1)]
        out.append(dict(seed=seed,results=results))
    return out

if __name__=='__main__':
    assert not (DEST/'protect.json').exists()
    start=time.monotonic()
    assert trigger0()
    data=read(DEST/'lock.json')['data']
    val=np.array(flight['validation'])
    truth=plant().trace(task,val,HZ)
    plain,fit,code=rewrite()
    result={mode+'-'+t+'-'+k:fn(d,k=='drift',val,truth)for mode,fn in [('plain',plain),('guard',fit)]
            for t,d in data.items()for k in ('clean','drift')}
    for name,r in result.items():
        assert all('minima' in a['diag'] for a in r[key]['runs'])
        assert all(('admissible' in a['diag'])==name.startswith('guard') for a in r[key]['runs'])
    stats=sensitivity(data)
    write(DEST/'protect.json',dict(rows=result,source=code,sensitivity=stats,parent=sha(DEST/'lock.json'),
                                 code=sha(U/'protect.py'),seconds=time.monotonic()-start))
    print(read(DEST/'protect.json')['seconds'])
    for k,r in result.items():
        if k.startswith('plain'):continue
        print(k,[(l['g'],len(l['diag']['admissible']),l['diag']['incumbent']!=l['winner'])for l in r[key]['runs']if l['arm']=='learn'])
    for t in ('24','88'):
        e=abs(np.array([s['results'][t]for s in stats])-5)
        print(t,np.median(e,axis=(0,2)),(e[:,0]<e[:,1]).sum())
