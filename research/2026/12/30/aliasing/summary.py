from selectors0 import *
records=read(DEST/'recheck.json')
lock=read(DEST/'protect.json')
assert records['lock']==sha(DEST/'protect.json')
for k,rows in records['rows'].items():
    r=rows[int(key)]
    def force(tag):return np.mean(np.array(r['models'][r['arms'][tag+'3']]['errors'])[:,2])
    runs=lock['rows'][k][key]['runs']
    assert all(len(a['trials'])==6 for a in runs)
    for i in range(3):
        a,b,c,d,h,j=runs[6*i:6*i+6]
        assert a['parent']==b['parent']==c['parent'] and d['parent']==root
        assert a['seed']==b['seed']==h['seed']==j['seed']
    assert 'minima' in a['diag']
    print(k,[round(float(force(tag)),4)for tag in ('learn','cut','local','random')],sum(a['winner']!=a['parent']for a in runs if a['arm']=='learn'))
