from selectors0 import *
l=read(DEST/'lock.json');d=read(DEST/'eval.json')
assert d['lock']==sha(DEST/'lock.json')
data=l['data']
assert data['24']['noise']==data['88']['noise']
s,t=[np.array(x['plans'])for x in data.values()]
assert (t[:,1]-s[:,1]==64).all() and (s[1::2,2:4]==t[1::2,2:4]).all()
for x in (s,t):assert (x[::2,1]==x[1::2,1]).all()
for name,rows in l['rows'].items():
    r=rows[key]
    assert all(digest(m)==k for k,m in r['programs'].items())
    for i in range(3):
        a,b,c,z,h,j=r['runs'][6*i:6*i+6]
        assert a['parent']==b['parent']==c['parent'] and z['parent']==root
        assert a['seed']==b['seed']==h['seed']==j['seed']
        assert all(len(x['trials'])==6 for x in (a,b,c,z,h,j))
    for hz,tests in d['extra']['tests'].items():
        v=tests[name]
        def err(a):return np.array(v[a]['errors'])
        def bad(a,b):return int((err(a)>err(b)).any(1).sum())
        print(name,hz,[round(float(err(a)[:,2].mean()),4)for a in ('learn','cut','local','random','forget')],bad('local','random'),bad('learn','cut'))
    print(read(DEST/'decision.json')['conditions'][name]['passed'])
