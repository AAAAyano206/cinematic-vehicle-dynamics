"""Identify clipping cases and leave them out only in a sensitivity diagnostic."""
import sys,copy,hashlib,tempfile
from pathlib import Path
D=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(D),str(D.parent/'2026-12-29-events/code')]
from runtime import *
from metric import decode,loss
p=read(D/'results/predictions.json')
y=decode(read(D/'results/truth.json')['y'])
def restore(t):return t if type(t)==int else (t[0],restore(t[1]),restore(t[2]),t[3])
with tempfile.TemporaryDirectory()as tmp:
    dll=Path(tmp)/'model.so'
    build(dll);load(dll)
    j=1
    row=p['rows'][j]
    q=inputs(np.random.SeedSequence(p['seeds'][0]).spawn(2)[j])[2]
    m=copy.deepcopy(row['log']['first']['guarded'])
    for r in m:r['terms']=list(map(restore,r['terms']))
    a,b,_=rollout(m,q)
    assert hashlib.sha256(b''.join(a[k].astype('<f8').tobytes()for k in ('q','v','f'))).hexdigest()==row['models']['first']['hash']
    hit=[i for i in range(len(q))if rollout(m,q[i:i+1])[1]]
    assert b==len(hit)==1
    i=hit[0]
    print('first psi clip',i,q[i], 'max abs q m',abs(a['q'][i]).max())
    mask=np.ones(y.shape[:3],bool);mask[j,i//64*2:i//64*2+2,i%64]=False
    for arm in ('start','first','third','randomthird','disagreethird','amplitudethird','cut3','frozen3'):
        z=decode([r['models'][arm]['obs']for r in p['rows']]).reshape(4,2,64,7).repeat(2,axis=1)
        e=loss(z,y)[...,1:].mean(-1)
        print(arm,'all / excluding one / excluding whole first psi',e.mean(),e[mask].mean(),e[[0,2,3]].mean())
    for arm in ('first','second','third'):
        m=copy.deepcopy(row['log'][arm]['guarded'])
        for r in m:r['terms']=list(map(restore,r['terms']))
        a,b,_=rollout(m,q)
        assert hashlib.sha256(b''.join(a[k].astype('<f8').tobytes()for k in ('q','v','f'))).hexdigest()==row['models'][arm]['hash']
        print(arm,'case maxima q,v and last q,v',abs(a['q'][i]).max(),abs(a['v'][i]).max(),a['q'][i,-1],a['v'][i,-1])
    sys.path.insert(0,str(D/'holdout'))
    from plant import trace
    a=trace('psi',q[i:i+1],4800)
    print('truth',abs(a['q']).max(),abs(a['v']).max(),a['q'][0,-1],a['v'][0,-1])
