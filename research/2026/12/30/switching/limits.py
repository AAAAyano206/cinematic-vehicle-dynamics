"""Reconstruct archived predictions only. No call to a physical reference."""
from switch import *
start=time.monotonic()
assert not (R/'limits.json').exists()
lock=read(R/'lock.json')['rows']['21']
record=read(R/'eval.json')['rows'][21]
row,x,q,_,_=list(cases())[21]
archive=read(D.parent/"2026-12-29-counter/results/local.json")["rows"][21]
grid=np.unique(np.vstack([l["probe"]for l in archive["logs"].values()]),axis=0)
assert len(grid)==300
out={}
for key in sorted(set(lock['deployed'].values())):
    out[key]={}
    for name,inputs0 in [('hash',q),('gridhash',grid)]:
        a=integrate(lock['programs'][key],inputs0)[0]
        assert checksum(a)==record['models'][key][name]
        acc=np.abs(np.diff(a['v'],axis=1)*HZ)
        force=a['f']
        assert np.isfinite(acc+force).all()
        out[key][name]=dict(a=float(acc.max()),f=float(force.max()),
                            hits=int(((acc>1e5)|(force>1e6)).any(1).sum()))
write(R/'limits.json',dict(rows=out,seconds=time.monotonic()-start,parent=sha(R/'eval.json')))
print(len(out),[max(x[k] for r in out.values() for x in r.values()) for k in ('a','f','hits')],read(R/'limits.json')['seconds'])
