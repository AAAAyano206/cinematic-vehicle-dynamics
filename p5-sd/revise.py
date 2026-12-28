"""Reverse steering in the road coordinate system, keep physical cameras and handedness."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import runpy
params=runpy.run_path(str(Path(__file__).parents[1]/"side"/"generate.py"))
DRIVERS,p4,OUT,json,write_pulse,np,RESTITUTION=(params[k] for k in "DRIVERS p4 OUT json write_pulse np RESTITUTION".split())
from dataclasses import replace
drivers=tuple(replace(c,y=-c.y,lanes=tuple((u,v,-z) for u,v,z in c.lanes)) for c in DRIVERS)
p4.RESTITUTION=RESTITUTION
OUT=Path(__file__).resolve().parent
# When the contact falls on the wheel tub move the car forward station toward
# the rear door. Reject repeated impulses, yaw runaway and failure to separate.
log=[];best=1e6
for lead in [3.7,3.34,3.04,2.80,2.64,2.46]:
 pair=(replace(drivers[0],x=lead),drivers[1])
 row,aux,hits=p4.simulate(pair)
 count=len(hits)
 if not count:continue
 h=hits[0]
 x,y=h['contact_a_body_m']
 gap=abs(row[0,-1,2]-row[1,-1,2])
 angle=np.rad2deg(abs(row[:,:,3])).max()
 cost=abs(x+.40)+10*(count!=1)+10*(gap<4.)+max(0,angle-16)+10*(y<.88)
 print(lead,count,x,gap,angle,cost,flush=True)
 log.append(dict(lead=lead,count=count,station=x,gap=gap,angle=angle,loss=cost))
 if cost<best:
    winner=(row,aux,hits,pair);best=cost
(OUT/'trials.json').write_text(json.dumps(log,indent=2)+'\n')
row,aux,hits,pair=winner
assert best<.47
fine,_,finehits=p4.simulate(pair,hz=2400)
assert len(finehits)==1 and abs(hits[0]['t']-finehits[0]['t'])<.001
assert not p4.pair_metrics(row,hits)['overlap_sample_count']
for i,k in enumerate('ab'):p4.write_csv(OUT/('15'+k+'.csv'),row[i],aux[i])
write_pulse(OUT/'15pulse.csv',row[0,:,0],hits[0])
(OUT/'strike.json').write_text(json.dumps({'15':hits},indent=2)+'\n')
