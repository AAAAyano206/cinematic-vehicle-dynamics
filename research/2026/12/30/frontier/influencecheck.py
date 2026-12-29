"""Reproduce the single-swap audit from stored labels."""
from influence import *

def audit_influence():
    report=read(RESULT/'influence.json')
    assert sha(HERE/'influence.py')==report['code']
    assert all(sha(RESULT/p)==h for p,h in report['sources'].items())
    rows=diagnose()
    assert rows==report['rows'] and len(rows)==56
    assert len({(r['removed'],r['added']) for r in rows})==56
    for k in ('learn','cut'):
        print(k,'changed actions',sum(any(r[k]['flips']) for r in rows))
    divergent=[r for r in rows if any(r['disagreement'])]
    assert len(divergent)==1
    r=divergent[0]
    print('swap',r['removed'],r['added'],'differences',r['disagreement'])
    for j in (1,2):
        X,Y=arrays(read(RESULT/f'measure-{j}.json')['records'])
        for k in ('learn','cut'):
            v=Y[np.arange(len(X)),prediction(r[k]['rule'],X)]
            print(j,k,'mean',v.mean(),'worst',v.max())
if __name__=='__main__':
    audit_influence()
