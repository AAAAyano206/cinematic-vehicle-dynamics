"""Post hoc attribution only. No new holdout. Remove both policy-history channels."""
from grammar import *

def replay(lock):
    rng=np.random.default_rng(58102)
    history=[]
    selected=[]
    for log in lock['logs']:
        frozen=rng.bit_generator.state
        original,_=select(log['pool'],history,lock['original'],rng)
        assert original==log['active']
        rng.bit_generator.state=frozen
        ix,_=select(log['pool'],[],lock['original'],rng)
        assert list(rng.choice(24,8,replace=False))==log['random']
        selected.append(ix)
        history.append(log['methods']['learn'])
    return selected

def reconstruct(lock,cache):
    ms,_,_=start_programs()
    lookup=read(RESULT/'causal.json')['cache']
    data=[];methods=[];records=[]
    selected=replay(lock)
    for log,ids in zip(lock['logs'],selected):
        for i in ids:
            env=log['pool'][i]
            values=[]
            for m in ms:
                direct=lookup[digest(m)]
                values.append([choose(direct[0],trial)['cost'] for trial in (cache[digest(env['model'])],direct)])
            data.append(dict(env,costs=values))
        method=fit(data,None)
        methods.append(method)
        records.append(dict(g=log['g'],selection=ids,overlap=len(set(ids)&set(log['active'])),method=method))
    return records

if __name__=='__main__':
    target=RESULT/'sampling.json'
    assert not target.exists()
    start=time.monotonic()
    source=RESULT/'grammar.json'
    lock=read(source)
    assert lock['code']==sha(HERE/'grammar.py')
    selected=replay(lock)
    cache=lock['cache']
    missing={digest(e['model']):e['model'] for row,ids in zip(lock['logs'],selected)
             for i in ids for e in [row['pool'][i]] if digest(e['model']) not in cache}
    assert len(missing)==1
    assert not any(h in read(RESULT/file)['cache'] for file in ('causal.json','measure-1.json','measure-2.json') for h in missing)
    val=np.array(psi_inputs['validation'])
    truth=lab.rig().trace('psi',val,hz)
    added={h:branch(m,truth,val) for h,m in missing.items()}
    records=reconstruct(lock,cache|added)
    write(target,dict(records=records,added=added,seconds=time.monotonic()-start,
                      parent=sha(source),code=sha(HERE/'sampling.py')))
    print(read(target)['seconds'],[r['overlap'] for r in records], [r['method']['rule'] for r in records])
