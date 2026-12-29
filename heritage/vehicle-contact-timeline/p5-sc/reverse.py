"""Reverse steering in the road coordinate system, keep physical cameras and handedness."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import runpy
params=runpy.run_path(str(Path(__file__).with_name("generate.py")))
DRIVERS,p4,OUT,json,write_pulse,np,RESTITUTION=(params[k] for k in "DRIVERS p4 OUT json write_pulse np RESTITUTION".split())
from dataclasses import replace
drivers=tuple(replace(c,y=-c.y,lanes=tuple((u,v,-z) for u,v,z in c.lanes)) for c in DRIVERS)
p4.RESTITUTION=RESTITUTION
rows,aux,hits=p4.simulate(drivers)
off,_,_=p4.simulate(drivers,contact=False)
assert len(hits)==1 and hits[0]['contact_a_body_m'][1]>.85
assert not p4.pair_metrics(rows,hits)['overlap_sample_count']
for i,k in enumerate('ab'):
 p4.write_csv(OUT/('14'+k+'.csv'),rows[i],aux[i])
 prev=np.loadtxt(OUT/('13'+k+'.csv'),delimiter=',',skiprows=1)
 assert np.allclose(rows[i,:,1],prev[:,1],atol=1e-6) and np.allclose(rows[i,:,2],-prev[:,2],atol=1e-6)
 assert np.allclose(rows[i,:,15:19],prev[:,[16,15,18,17]],atol=1e-4)
write_pulse(OUT/'14pulse.csv',rows[0,:,0],hits[0])
(OUT/'reverse.json').write_text(json.dumps({'14':hits},indent=2)+'\n')
