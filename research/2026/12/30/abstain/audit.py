from observe import *
e=read(B/'eval.json')
l=read(B/'lock.json')
assert e['lock']==sha(B/'lock.json')
for tag,rows in l['rows'].items():
    r=rows[key]
    old=np.empty((0,2))
    for g in range(3):
        a,b,c,d,h,i=r['runs'][6*g:6*g+6]
        assert a['parent']==b['parent']==c['parent'] and d['parent']==root
        now=points(l['data'],g,False,tag=='drift')
        weight,cv=vote(now,old,r['programs'][a['parent']])
        assert weight==a['weight'] and cv==a['cv']
        old=np.vstack([old,now])
        print(tag,g+1,weight,a['winner']==b['winner'],a['winner']==c['winner'])
    print('distinct',[len(set(h for row in r['runs']if row['arm']==arm for h in row['trials'])) for arm in arms])
    for hz,tests in e['extra']['tests'].items():
        out=tests[tag]
        print(hz,[round(float(np.mean(np.array(v['errors'])[:,2])),4)for v in out.values()])
        first=np.array(out['learn']['errors'])
        print('harms',[(first>out[a]['errors']).any(1).sum().item()for a in ('cut','random')])
    assert not any(z['bad']+z['gridbad'] for row in e['rows'][tag]for z in row['models'].values())
