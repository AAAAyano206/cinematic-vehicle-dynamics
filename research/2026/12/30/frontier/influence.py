"""Post hoc one-swap sensitivity. No integration, no selection, no new blind claims."""
from sampling import *

def diagnose():
    lock=read(RESULT/'grammar.json')
    extra=read(RESULT/'sampling.json')
    assert extra['parent']==sha(RESULT/'grammar.json')
    cache=lock['cache']|extra['added']
    ms,_,_=start_programs()
    orig=read(RESULT/'causal.json')['cache']
    row=lock['logs'][2]
    eligible={i for i,e in enumerate(row['pool']) if digest(e['model']) in cache}
    alternatives=sorted(eligible-set(row['active']))
    assert set(alternatives) == (set(row['random'])|set(extra['records'][2]['selection']))-set(row['active'])
    def tagged(i):
        e=row['pool'][i]
        costs=[]
        for parent in ms:
            incumbent=orig[digest(parent)]
            costs.append([choose(incumbent[0],v)['cost'] for v in (cache[digest(e['model'])],incumbent)])
        return dict(e,costs=costs)
    data=lock['active']
    assert [tagged(i) for i in row['active']]==data[16:]
    ref=row['methods']['learn']['rule']
    Xs=[arrays(read(RESULT/f'measure-{i}.json')['records'])[0]for i in (1,2)]
    def inspect(rule):
        return dict(rule=rule,flips=[int(np.sum(prediction(rule,X)!=prediction(ref,X))) for X in Xs])
    rows=[]
    for j,removed in enumerate(row['active']):
        for added in alternatives:
            clone=list(data)
            clone[16+j]=tagged(added)
            left=inspect(fit(clone,lock['logs'][1]['methods']['learn'])['rule'])
            right=inspect(fit(clone,None)['rule'])
            rows.append(dict(removed=removed,added=added,learn=left,cut=right,
                disagreement=[int(np.sum(prediction(left['rule'],X)!=prediction(right['rule'],X))) for X in Xs]))
    return rows
if __name__=='__main__':
    start=time.monotonic()
    target=RESULT/'influence.json'
    assert not target.exists()
    rows=diagnose()
    write(target,dict(rows=rows,seconds=time.monotonic()-start,code=sha(HERE/'influence.py'),
          sources={p:sha(RESULT/p) for p in ('grammar.json','sampling.json','measure-1.json','measure-2.json','causal.json')}))
    print(len(rows),read(target)['seconds'])
    for k in ('learn','cut'):
        print(k,sum(any(r[k]['flips']) for r in rows),sum(isinstance(r[k]['rule']['term'],list) for r in rows))
    print('different',sum(any(r['disagreement']) for r in rows))
    print('observed',[r for r in rows if (r['removed'],r['added'])==(16,3)])
