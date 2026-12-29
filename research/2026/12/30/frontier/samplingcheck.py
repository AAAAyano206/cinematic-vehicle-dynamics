"""Check both cuts against the archived measurement batches. No new simulation."""
from sampling import *
from measurement import evaluate0

def check():
    result=read(RESULT/'sampling.json')
    lock=read(RESULT/'grammar.json')
    assert result['code']==sha(HERE/'sampling.py')
    assert result['parent']==sha(RESULT/'grammar.json')
    assert len(result['added'])==1 and not set(result['added']).intersection(lock['cache'])
    assert len(next(iter(result['added'].values())))==6
    records=reconstruct(lock,lock['cache']|result['added'])
    assert records==result['records']
    for r,log in zip(records,lock['logs']):
        log['methods']['cut']=r['method']
        print(r['g'],r['overlap'],[log['methods'][k]['rule']['threshold'] for k in ('learn','cut')])
    for i in [1,2]:
        sample=read(RESULT/f'measure-{i}.json')
        assert sample['parent']==result['parent']
        d=evaluate0(sample['records'],lock)
        print(i,d['passed'])
        for g in '123':
            a,b=[d['metrics'][k+g]for k in ('learn','cut')]
            assert a==sample['metrics']['learn'+g]
            print(g,sum(x!=y for x,y in zip(a['actions'],b['actions'])),a['mean'],b['mean'],a['worst'],b['worst'])
if __name__=='__main__':
    check()
