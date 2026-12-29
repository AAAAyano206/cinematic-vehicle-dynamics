"""Offline audit, no new physical queries."""
from switch import *

l,e,p,b=[read(R/(name+'.json')) for name in ('lock','eval','pulse','paired')]
assert l['code']==sha(D/'switch.py')
assert e['lock']==sha(R/'lock.json')
assert p['parent']==sha(R/'eval.json') and b['parent']==sha(R/'pulse.json')
r=l['rows']['21']
assert all(digest(m)==k for k,m in r['programs'].items())
assert len(r['runs'])==9 and all(len(a['trials'])==6 for a in r['runs'])
for g in (1,2,3):
    a,c,z=r['runs'][3*g-3:3*g]
    assert a['parent']==c['parent']==(digest(r['root']) if g==1 else r['deployed']['learn'+str(g-1)])
    assert z['parent']==digest(r['root'])
    for arm in (a,c,z):
        assert arm['selected']==r['deployed'][arm['arm']+str(g)]
for h,group in b['rows'].items():
    assert len(group['loaded'])==32 and min(group['loaded'])==4*int(h)//4800
    a,c=[group['results'][k] for k in ('learn3','geometry')]
    assert np.mean(a['local'])<np.mean(c['local'])
    print(h,'local wins',sum(np.array(a['local'])<c['local']))
assert len(e['rows'])==24
case=e['rows'][21]
def model(k):return case['models'][case['arms'][k]]
def harms(k,j,metric):
    return int((np.array(model(k)[metric])>model(j)[metric]).any(1).sum())
assert harms('learn3','start','errors')==0
assert harms('learn2','learn1','errors')==2
assert harms('learn3','cut3','griderrors')==2
print('Fixed regression veto confirmed')
