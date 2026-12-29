from crosscheck import compare
from shadow import *
import tempfile
if __name__=='__main__':
    assert not (RESULT/'jetcheck.json').exists()
    st=time.monotonic()
    lock=read(RESULT/'jet.json')
    assert lock['code']==sha(HERE/'jet.py') and lock['parent']==sha(RESULT/'shadow.json')
    r=lock['rows']['21']
    assert all(digest(m)==h for h,m in r['programs'].items())
    for g in range(3):
        group=r['runs'][8*g:8*g+8]
        assert group[0]['parent']==group[1]['parent']==group[4]['parent']
        assert group[2]['parent']==r['deployed']['prior']
        for a in group:
            inc=a['incumbent'];allowed=[inc]
            assert len(a['trials'])==6
            for t in a['trials']:
                diff=np.array(r['errors'][t['h']])-r['errors'][inc]
                assert np.flatnonzero((diff>0).any(1)).tolist()==t['rows']
                if not t['over']and not t['rows']:allowed.append(t['h'])
            assert min(allowed,key=r['cost'].get)==a['winner']
    with tempfile.TemporaryDirectory() as tmp:
        lab.setup_lag(Path(tmp))
        lab.check.rollout=roll
        lab.check.test=lab.probe
        lab.check.unpack=lambda m:m
        rows=lab.check.evaluate(lock['rows'])
    old=read(RESULT/'crosscheck.json')['rows']
    for i,(a,b)in enumerate(zip(old,rows)):
        if i!=21:assert a==b
        else:
            for name in ('prior','start'):assert a['models'][a['arms'][name]]==b['models'][b['arms'][name]]
    case=rows[21]
    verdict=compare(case)
    result=dict(sha=sha(RESULT/'jet.json'),rows=rows,comparisons=verdict,seconds=time.monotonic()-st)
    write(RESULT/'jetcheck.json',result)
    print(result['seconds'])
    for g,v in enumerate(verdict,1):
        print(g,[name for name in v if v[name]['passed']],v['timed'+str(g)],v['cut'+str(g)])
        print(np.mean(case['models'][case['arms']['learn'+str(g)]]['errors'],0))
