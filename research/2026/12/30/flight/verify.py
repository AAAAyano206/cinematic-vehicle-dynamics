"""Validate frozen records without running a new experiment."""
from check import *
p=F/'results/lock.json'
lock=read(p)
assert lock['code']==sha(F/'flight.py')
a,b=[read(F/f'results/{k}.json')for k in ('check','replay')]
assert a['lock']==b['lock']==sha(p)
assert len(a['rows'])==len(b['rows'])==24
for j,(x,y)in enumerate(zip(a['rows'],b['rows'])):
    assert x['arms']==y['arms']
    baseline=x['models'][x['arms']['start']]
    assert baseline['hash']==y['models'][y['arms']['start']]['hash']
    for m in y['models'].values():
        assert m['v1']==baseline['v1']
        assert np.isfinite(m['errors']).all()
    if str(j)not in lock['rows']:
        assert len(x['arms'])==len(y['arms'])==1
        continue
    r=lock['rows'][str(j)]
    for key,raw in r['programs'].items():assert digest(unpack(raw))==key
    assert np.allclose(np.array(r['intervention']['velocity_response'])[:,0],1.)
    for name,logs in r['runs'].items():
        for g,l in enumerate(logs,1):
            assert len(l['shared']['trials'])==len(l['clean']['trials'])==6
            for channel,idx in [('learn','pick'),('cut','cut')]:
                z=l['shared'];k=z[idx]
                result=r['deployed'][name+channel+str(g)]
                assert y['arms'][name+channel+str(g)]==result
                if k is None:assert result==z['parent']
                else:
                    new=z['trials'][k]
                    assert not new['clipped'] and new['loss']<z['prior']
                    prog=r['programs'][result]
                    assert [w[0]for w in prog[2]['weights']]==new['coef']
                    assert prog[2]==prog[3]
print('verified')
