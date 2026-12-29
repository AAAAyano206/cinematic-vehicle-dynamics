"""Read-only falsification report. Passing this audit never grants L4."""
import json
import numpy as np
from sampling import RESULT, read, sha, reconstruct, HERE
from measurement import evaluate0

def failures(metrics,g):
    current=metrics['learn'+str(g)]
    why=[]
    for tag in ('learn'+str(g-1),'cut'+str(g),'reset'+str(g)):
        peer=metrics[tag]
        if not np.isfinite([current['mean'],current['worst'],peer['mean'],peer['worst']]).all():
            raise ValueError('non-finite score')
        if current['mean']>=peer['mean']:
            why.append('no_strict_gain:'+tag)
        if current['worst']>peer['worst']:
            why.append('tail_regression:'+tag)
    return why

def report():
    if not __debug__:
        raise RuntimeError('do not disable evidence checks')
    lock=read(RESULT/'grammar.json')
    counter=read(RESULT/'sampling.json')
    assert lock['code']==sha(HERE/'grammar.py')
    assert counter['code']==sha(HERE/'sampling.py')
    assert counter['parent']==sha(RESULT/'grammar.json')
    records=reconstruct(lock,lock['cache']|counter['added'])
    assert records==counter['records'] and len(records)==len(lock['logs'])==3
    out=dict(scope='post_hoc_existing_measurements',promotion_allowed=False,generations=[],batches=[])
    for row,log in zip(records,lock['logs']):
        a=log['methods']['learn']
        b=row['method']
        assert len(set(row['selection']))==len(set(log['active']))==8
        def terms(m):
            return {json.dumps(r['term'])for r in m['board']if type(r['term'])==list}
        def policy(m):
            return [m['rule'][k]for k in ('term','sign','threshold')]
        out['generations'].append(dict(g=row['g'],changed_environments=8-row['overlap'],
            candidate_change=terms(a)!=terms(b),deployed_change=policy(a)!=policy(b)))
        log['methods']['cut']=b
    for j in (1,2):
        sample=read(RESULT/f'measure-{j}.json')
        assert sample['parent']==counter['parent'] and len(sample['records'])==24
        result=evaluate0(sample['records'],lock)
        metrics=result['metrics']
        diffs=[]
        for g in '123':
            a,b=[metrics[tag+g]for tag in ('learn','cut')]
            assert a==sample['metrics']['learn'+g]
            assert len(a['actions'])==len(b['actions'])==72
            diffs.append(sum(x!=y for x,y in zip(a['actions'],b['actions'])))
        rejected=[failures(metrics,g)for g in (2,3)]
        assert [not x for x in rejected]==result['passed']
        out['batches'].append(dict(seed=sample['seed'],changed_actions=diffs,reasons=rejected))
    return out

if __name__=='__main__':
    print(json.dumps(report(),indent=2))
