"""Raise approach speed while preserving strike time and all four attachment limits."""
from pathlib import Path
import sys,json,time
import numpy as np
from dataclasses import replace
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'load'))
import replay as law
a,b=law.p5.DRIVERS
def test(delta,hz=600):
    args=a,replace(b,speed=b.speed+delta,x=b.x-1.673*delta)
    data,pulse,structure,*_=law.solve(hz,'coupled',args)
    force=pulse[:,3];loaded=np.flatnonzero(force>0)
    summary=dict(hz=hz,delta=delta,yaw=float(np.rad2deg(abs(data[:,:,3])).max()),min_load=float(data[:,:,15:].min()),gap=float(data[0,-1,1]-data[1,-1,1]),slack=float(np.max((structure[:,1]-structure[:,2])*.24)),released=int(4*structure[-1,4]),first=float(pulse[loaded[0],0]),last=float(pulse[loaded[-1],0]),episodes=int(1+(np.diff(loaded)>1).sum()),impulse=float(force.sum()/hz))
    summary['ok']=summary['yaw']<20 and summary['gap']>6 and summary['episodes']==1 and summary['min_load']>0
    print(summary,flush=True)
    return summary,(data,pulse,structure)
start=time.monotonic()
hist=[];d=0.
for i in range(10):
    z,v=test(d);hist.append(z)
    if z['ok'] and z['released']==4:break
    if z['ok']:d+=min(1.1,max(.22,(.0245-z['slack'])*355.))
    else:
        prev=[q['delta'] for q in hist if q['ok']]
        if not prev or d-max(prev)<.045:break
        d=.5*(d+max(prev))
    d=round(d,5)
best=max((q for q in hist if q['ok']),key=lambda z:z['slack'])
record,(data,pulse,structure)=test(best['delta'],1200)
if record['ok']:
 for suffix,values in zip(['a','b','pulse','structure'],[*data,pulse,structure]):
    f=out.parent/'load'/('18'+suffix+'.csv')
    law.p5.save_csv(out/('21'+suffix+'.csv'),values,f.open().readline().strip())
(out/'outcome.json').write_text(json.dumps(dict(trials=hist,confirm=record,seconds=time.monotonic()-start),indent=2)+'\n')
