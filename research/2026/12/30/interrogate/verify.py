from ask import *
lock=read(O/'lock.json');ev=read(O/'eval.json')
assert ev['lock']==sha(O/'lock.json') and lock['code']==sha(P/'ask.py')
r=lock['rows']['21']
print(ev['seconds'])
for arm in ('learn','cut','reset'):
    a=[t['key'] for row in r['runs'] if row['arm']==arm for t in row['trials']]
    print(arm,len(a),len(set(a)))
    assert len(a)==18
for g in range(3):
    a,b,c=r['runs'][3*g:3*g+3]
    assert a['parent']==b['parent'] and a['seed']==b['seed']
    assert c['parent']==digest(original)
assert all(digest(m)==k for k,m in r['programs'].items())
for hz,d in ev['extra'].items():
    print(hz,len(d['schedules']))
    sch=np.array(d['schedules'])
    assert len(set(map(tuple,sch)))==len(sch)
    for name,ids in zip(d['arms'],d['mapping']):
        assert np.array_equal(sch[ids,0],np.arange(48))
        f,g=[np.array(d['out'][m]['local'])[ids] for m in ('force','geometry')]
        a,b=[np.array(d['out'][m]['global_errors'])[ids,2] for m in ('force','geometry')]
        print(name,f.mean(),g.mean(),(g-f).mean(),sum(g>f),a.mean(),b.mean())
case=ev['rows'][21]
def get(name):return case['models'][case['arms'][name]]
for name in ('prior','cut3','reset3'):
    print(name,[(np.array(get('learn3')[metric])>get(name)[metric]).any(1).sum().item()for metric in ('griderrors','errors')])
