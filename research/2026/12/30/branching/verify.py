"""Verify selection and stage lock without changing any stored result."""
from evaluate import *
frozen=read(FOLDER/'results/lock.json')
scores=read(FOLDER/'results/scores.json')
assert scores['lock']==sha(FOLDER/'results/lock.json')
assert frozen['code']==[sha(FOLDER/n)for n in ('metricfit.py','study.py')]
assert frozen['data']==sha(EXP_DIR/'results/test.json')
assert len(scores['rows'])==24
for j,record in frozen['logs'].items():
    used=set()
    for arm in ('active','random'):
        old=[];history=np.zeros(6)
        for n,l in enumerate(record[arm],1):
            assert l['seen'][:len(old)]==old and len(set(l['seen']))==4*n
            old=l['seen'];used.update(old)
            for name in ['step','clean']:
                step=l[name]
                assert len(step['options'])==6
                now=np.array([t['loss']for t in step['options']])
                prior=history if name=='step' else np.zeros(6)
                assert np.array_equal(step['history'],prior)
                assert np.argmin(now+.5*prior)==step['picked']
                assert np.argmin(now)==step['cut']
                if name=='step':history=.5*(now+history)
    assert sorted(used)==record['exclude']
    r=scores['rows'][int(j)]
    assert r['grid']['excluded']==len(used)
    for key in ('grid','query'):
        for h,v in r[key]['records'].items():
            assert h==digest(v['used'])
assert read(FOLDER/'results/stress.json')['code']==frozen['code'][0]
print('verified')
