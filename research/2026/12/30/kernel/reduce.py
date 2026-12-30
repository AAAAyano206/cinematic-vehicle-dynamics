"""Verify remote receipts, then independently evaluate the union of deployed equations."""
from regression import grammar as g,replay
import sys,numpy as np,json,time
from pathlib import Path
def check(dat):
    begin=time.monotonic()
    assert [r['seed']for r in dat]==list(range(501,513))
    bank={}
    for item in dat:
        assert item['code']==g.sha(Path(__file__).with_name('search.py'))
        assert item['input_hashes']==dat[0]['input_hashes']
        for h,m in item['programs'].items():
            assert g.digest(m)==h
            if h in item['deployed'].values():bank[h]=m
        assert len(item['logs'])==18 and all(len(row['trials'])==5 for row in item['logs'])
        assert len({v for k,v in item['deployed'].items() if k.endswith('1')})==1
    frozen,counts,scores,inactive=replay(bank)
    old=sum(o['bad']+o['gridbad'] for o in inactive)
    comparisons=[]
    for item in dat:
        h=item['deployed']
        for gen in [1,2,3]:
            name='full'+str(gen)
            a=scores[h[name]]
            errors=np.mean(a['errors'],axis=0)
            for other in [k for k in h if k.endswith(str(gen))and k!=name]+['start'if gen==1 else 'full'+str(gen-1)]:
                b=scores[h[other]]
                def harms(key):return int((np.array(a[key])>b[key]).any(1).sum())
                q,p=harms('errors'),harms('griderrors')
                wins=int(g.lab.improves(a['table'],b['table'])[1].sum())
                bad=old+a['bad']+a['gridbad']
                comparisons.append(dict(seed=item['seed'],generation=gen,peer=other,identical=h[name]==h[other],
                  query_harm=q,probe_harm=p,strict=wins,bad=bad,force=float(errors[2]),passed=q==p==bad==0 and wins==4))
    return dict(distinct=len(bank),counts=counts,comparisons=comparisons,frozen=frozen,seconds=time.monotonic()-begin)
if __name__=='__main__':
    d=Path(__file__).parent/'results'
    target=d/'particles-fixed.json'
    assert not target.exists()
    results=check(json.loads((d/'particles.json').read_text()))
    target.write_text(json.dumps(results,allow_nan=False,indent=1)+'\n')
    print(results['distinct'],results['seconds'])
    for i in [1,2,3]:
        for name in ('double'+str(i),'start' if i==1 else 'full'+str(i-1)):
            rows=[r for r in results['comparisons']if r['generation']==i and r['peer']==name]
            print(i,name,sum(r['identical']for r in rows),sum(r['passed']for r in rows),np.median([r['force']for r in rows]))
