from observe import *
d=read(B/'repeat.json')
assert d['parent']==sha(B/'lock.json') and d['code']==sha(W/'repeat.py')
for scenario in ('clean','drift'):
    weights=[];costs=[];bootstrap=[]
    for b in d['batches']:
        m=b['rows'][scenario][key]
        weights.append([a['weight']for a in m['runs']if a['arm']=='learn'])
        costs.append([m['cost'][m['deployed'][a+'3']]for a in arms])
        bootstrap.append([t['sd'] for t in b['boot'][scenario]])
        for i in range(3):
            a,c,g,r,h,j=m['runs'][6*i:6*i+6]
            assert a['parent']==c['parent']==g['parent'] and r['parent']==root
            assert all(len(t['trials'])==6 for t in (a,c,g,r,h,j))
    vals=np.array(costs)
    print(scenario,weights)
    print('median',np.median(vals,0))
    print('active over random',sum(vals[:,4]<vals[:,5]),'main over cut',sum(vals[:,0]<vals[:,1]),'tie',sum(vals[:,0]==vals[:,1]))
    print('spread',np.median(bootstrap,0))
