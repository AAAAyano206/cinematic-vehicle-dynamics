"""Read-only audit of both locks, asymmetric crossings and actual control budgets."""
from tangent import *
for src,dst,code in [('lock','eval','tangent'),('strata','second','strata')]:
    path=ROOTDIR/f'results/{src}.json'
    frozen=read(path);result=read(ROOTDIR/f'results/{dst}.json')
    assert result['lock']==sha(path) and frozen['code']==sha(ROOTDIR/f'{code}.py')
    assert len(result['rows'])==24
    for j,row in enumerate(result['rows']):
        start=row['models'][row['arms']['start']]
        for r in row['models'].values():
            assert r['bad']==r['gridbad']==0 and r['v1']==start['v1']
        if str(j)not in frozen['rows']:continue
        record=frozen['rows'][str(j)]
        for tag,p in [('train',record['probe']),('held',result['held'][str(j)]['measure'])]:
            q,v=np.array(p['states'])[:,1:3].T
            Q=q[:,None]*.1+STENCIL[:,0]
            V=v[:,None]*10+STENCIL[:,1]
            assert (V<0).all()and(Q<0).all()
            assert np.allclose(p['axes'],np.eye(2))
            vn=V+np.array(p['target'])/HZ
            qn=Q+vn/HZ
            print(src,j,tag,len(v),int((vn>=0).any(1).sum()),int((qn>=0).any(1).sum()))
        for h,m in record['programs'].items():
            assert digest(unpack(m))==h
        for arm,runs in record['runs'].items():
            for g,r in enumerate(runs,1):
                assert r['main']['pool']==r['cut']['pool']
                assert r['main']['parent']==r['cut']['parent']
                for label,data in r.items():
                    assert len(data['trials'])==6
                    opts=[z for z in data['trials']if z['clips']==0 and z['cost']<data['prior']]
                    h=min(opts,key=lambda z:z['cost'])['model']if opts else data['parent']
                    assert h==data['winner']
                    if label!='clean':assert row['arms'][arm+('learn'if label=='main'else 'cut')+str(g)]==h
assert read(ROOTDIR/'results/matched.json')['code']==sha(ROOTDIR/'matched.py')
print('verified')
