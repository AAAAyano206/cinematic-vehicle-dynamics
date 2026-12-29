"""Reduce the offset of a severe shunt as a separate test. Keep bracket limits unchanged."""
import sys,json
from pathlib import Path
from dataclasses import replace
import numpy as np
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'load'))
import replay as law
a,b=law.p5.DRIVERS
original=law.p5.PADS
def assess(delta,offset,hz=600):
    # Move both pads laterally toward the beam center, preserve their world alignment.
    law.p5.PADS=tuple(p*np.array([1,offset]) for p in original)
    drivers=replace(a,y=offset*a.y),replace(b,speed=b.speed+delta,x=b.x-1.658*delta)
    data,pulse,structure,*_=law.solve(hz,'coupled',drivers)
    f=pulse[:,3];j=np.flatnonzero(f>0)
    result=dict(hz=hz,delta=delta,offset=offset,first=pulse[j[0],0],last=pulse[j[-1],0],yaw=np.rad2deg(abs(data[:,:,3])).max(),load=data[:,:,15:].min(),gap=data[0,-1,1]-data[1,-1,1],open=structure[-1,4],peak=pulse[:,2].max(),impulse=f.sum()/hz,episodes=1+int((np.diff(j)>1).sum()))
    result['valid']=bool(result['load']>0 and result['yaw']<20 and result['gap']>6 and result['episodes']==1 and result['peak']<.38)
    print(result,flush=True)
    return result,(data,pulse,structure)
if __name__=='__main__':
 hist=[];delta=3.6;offset=.56
 for i in range(12):
    z,_=assess(delta,offset);hist.append(z)
    if z['valid'] and z['open']==1:break
    if z['peak']>=.38:delta-=.4
    elif not z['valid']:offset*=.72
    else:delta+=.55
    offset=round(offset,5);delta=round(delta,3)
 z,(data,pulse,structure)=assess(delta,offset,1200)
 if z['valid'] and z['open']==1:
    for suffix,values in zip(['a','b','pulse','structure'],[*data,pulse,structure]):
        f=out.parent/'load'/('18'+suffix+'.csv')
        law.p5.save_csv(out/('22'+suffix+'.csv'),values,f.open().readline().strip())
 (out/'alignment.json').write_text(json.dumps(dict(trials=hist,confirm=z),indent=2)+'\n')
