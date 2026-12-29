from method import *
lock=read(SAVE/'lock.json')
data=read(SAVE/'eval.json')
assert data['lock']==sha(SAVE/'lock.json')
print(data['seconds'])
r=lock['rows'][key]
for i in range(3):
    a,b,c,d=r['runs'][i*4:i*4+4]
    assert a['pool']==b['pool'] and a['parent']==b['parent']
    assert c['parent']==r['deployed']['prior']
    for block in (a,b,c,d):
        assert [t['i']for t in block['trials']]==np.argsort(block['scores'])[:6].tolist()
        for t in block['trials']:assert digest(block['pool'][t['i']]['m'])==t['k']
    print(i+1,'trials shared',len(set(t['i']for t in a['trials'])&set(t['i']for t in b['trials'])),a['winner']==b['winner'])
for h,v in data['tests'].items():
    ids=np.array(v['mapping'])
    assert np.all(np.array(v['controls'])[ids,0]==np.arange(40))
    assert v['learn']==v['cut']
    def errors(k):return np.array(v['outputs'][v[k]]['errors'])[ids]
    e=errors('learn')
    diff=(errors('forget')-e)[:,:,2]
    idx=lock['policy']['active']
    print(h,len(v['controls']),diff.mean(1).round(4),diff[:-1].mean(),e[idx,:,2].mean(),(diff[idx]>0).sum(),(e[idx]>errors('empty')[idx]).any(1).sum())
    print('bad',[a['bad'] for a in v['outputs'].values()])
for tag in ('learn','cut','reset','legacy'):
    print(tag,len(set(t['k']for a in r['runs']if a['arm']==tag for t in a['trials'])))
