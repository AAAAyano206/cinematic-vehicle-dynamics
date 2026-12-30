"""Locate the first plastic increment in body coordinates. Freeze its support."""
import sys,json,numpy as np
from pathlib import Path
from door import frame_start_witness
p=Path(sys.argv[1])
q=np.load(p/'motion.npz')
states=q['teacher']
cfg=json.loads((p/'solve.json').read_text())
growth=np.flatnonzero(np.diff(states[:,20])>0)
assert len(growth) and (q['loads'][growth,3]>0).all()
i=int(growth[0])
point=frame_start_witness(states[i],cfg['witness'])['a_local_point_m']
assert point[1]>.45 and np.all(np.diff(states[:,20])>=0)
last=int(growth[-1])+1
assert np.ptp(states[last:,20])==0
print(json.dumps(dict(source_frame=i,first=i+1,last=last,point=point,mm=float(states[-1,20])*1000,drift_mm=float(np.ptp(states[last:,20]))*1000),indent=2))
