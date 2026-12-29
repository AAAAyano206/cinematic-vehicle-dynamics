from shadow import *
def test_unseen(r):
    x=np.random.default_rng(90418).uniform([.68,.68,.01],[1.32,1.32,.99],(48,3))
    assert not set(map(tuple,x))&set(map(tuple,psi_inputs['x']+psi_inputs['validation']))
    output={}
    for rate in (4800,9600):
        truth=lab.rig().trace('psi',x,rate)
        cache={}
        for name in SHADOW:
            h=r['deployed'][name+'3']
            if h in cache:continue
            a=lab.integrate(r['programs'][h],x,rate)[0]
            force=a['f']
            bad=int(((np.abs(np.diff(a['v'],axis=1)*rate)>1e5)|(force>1e6)).any(1).sum())
            cache[h]=dict(errors=scores(a,truth).tolist(),bad=bad,miss=int(((force>0)!=(truth['f']>0)).sum()))
        output[str(rate)]=cache
    return dict(x=x.tolist(),tests=output)
def compare(case):
    def get(name):return case['models'][case['arms'][name]]
    out=[]
    for g in range(1,4):
        a=get('learn'+str(g))
        group={}
        for name in ['prior' if g==1 else 'learn'+str(g-1)]+[arm+str(g)for arm in SHADOW[1:]]:
            b=get(name)
            def harms(f):return int((np.array(a[f])>b[f]).any(1).sum())
            strict=int(lab.improves(a['table'],b['table'])[1].sum())
            query=harms('errors');grid=harms('griderrors')
            group[name]=dict(query=query,grid=grid,strict=strict,same=a['hash']==b['hash'],
                passed=query==grid==a['bad']==a['gridbad']==0 and strict==4)
        out.append(group)
    return out
if __name__=='__main__':
    assert not (RESULT/'crosscheck.json').exists()
    st=time.monotonic()
    lock=read(RESULT/'shadow.json')
    assert lock['code']==sha(HERE/'shadow.py') and lock['parent']==sha(RESULT/'lock.json')
    assert fit_rule(read(RESULT/'lock.json')['rows'],'psi')==lock['rule']
    r=lock['rows']['21']
    assert all(digest(m)==h for h,m in r['programs'].items())
    # Active 21 now starts at Switching learn1. Keep all 24 original start hashes.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        lab.setup_lag(Path(tmp))
        lab.check.rollout=roll
        lab.check.test=lab.probe
        lab.check.unpack=lambda m:m
        rows={'shadow':lab.check.evaluate(lock['rows'])}
        count=25
    for old,new in zip(read(RESULT/'eval.json')['rows']['24-clean'],rows['shadow']):
        for k in ('hash','gridhash'):
            assert old['models'][old['arms']['start']][k]==new['models'][new['arms']['start']][k]
    case=rows['shadow'][21]
    previous=read(swpath.parent/'eval.json')['rows'][21]
    assert case['models'][case['arms']['prior']]==previous['models'][previous['arms']['learn1']]
    extra=test_unseen(r)
    comparisons=compare(case)
    data=dict(rows=rows['shadow'],calls=count,comparisons=comparisons,extra=extra,lock=sha(RESULT/'shadow.json'),seconds=time.monotonic()-st)
    write(RESULT/'crosscheck.json',data)
    print(data['seconds'],count)
    for g,comp in enumerate(comparisons,1):
        print(g,comp['timed'+str(g)],comp['cut'+str(g)])
    for rate,tests in extra['tests'].items():
        print(rate,[round(float(np.mean(np.array(tests[r['deployed'][name+'3']]['errors'])[:,2])),5)for name in SHADOW])
