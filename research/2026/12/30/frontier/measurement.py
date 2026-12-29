from grammar import *
def evaluate0(records,lock):
    X,R=arrays(records)
    def metrics(actions):
        loss=R[np.arange(len(R)),actions].reshape(-1,3)
        return dict(mean=float(loss.mean()),worst=float(loss.max()),mistakes=int(sum(loss.ravel()>0)),
                    environments=loss.mean(1).tolist(),actions=list(map(int,actions)))
    results=dict(original=metrics((X[:,0]<lock['original']['threshold']).astype(int)),
                 time=metrics(np.repeat([int(r['g']>1)for r in records],3)),
                 parent=metrics(np.ones(len(X),int)),measurement=metrics(np.zeros(len(X),int)))
    for log in lock['logs']:
        for name,method in log['methods'].items():
            results[name+str(log['g'])]=metrics(prediction(method['rule'],X))
    passed=[]
    for g in (2,3):
        a=results['learn'+str(g)]
        peers=['learn'+str(g-1),'cut'+str(g),'reset'+str(g)]
        passed.append(all(a['mean']<results[k]['mean'] and a['worst']<=results[k]['worst']for k in peers))
    return dict(metrics=results,passed=passed)

if __name__=='__main__':
    st=time.monotonic()
    src=RESULT/'grammar.json'
    lock=read(src)
    assert lock['code']==sha(HERE/'grammar.py')
    ctx=platform()
    used={digest(e['z']) for g in lock['logs']for e in g['pool']}
    for j,seed in enumerate([662901,662902]):
        target=RESULT/f'measure-{j+1}.json'
        if target.exists():
            prev=read(target)
            assert prev['parent']==sha(src) and prev['seed']==seed
            used.update(digest(e['z'])for e in prev['records'])
            continue
        start=time.monotonic()
        cache={}
        batch=generate(ctx,seed,24,shift=bool(j))
        for record in batch:
            assert digest(record['z'])not in used
            used.add(digest(record['z']))
            assert digest(record['model'])not in lock['cache']
        records=[label(ctx,e,cache) for e in batch]
        output=evaluate0(records,lock)
        write(target,dict(output,records=records,cache=cache,seed=seed,parent=sha(src),seconds=time.monotonic()-start))
        print(j+1,read(target)['seconds'],len(cache),output['passed'])
        for name,m in output['metrics'].items():print(name,round(m['mean'],5),round(m['worst'],5),m['mistakes'])
