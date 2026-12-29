"""Recompile the selected solver with observers only. Reject if any archived field changes."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
src=d/'layer128.cpp'
base=src.read_text()
def insert(k,v):
 global base
 assert base.count(k)==1,k
 base=base.replace(k,k+'\n'+v)
insert('thread_local double wheelAudit[8][auditFields]={};','''thread_local double probe[8][7];
extern "C" void export_probe(double *out){
 for(int i=0;i<8;i++)for(int j=0;j<7;j++)out[i*7+j]=probe[i][j];
}''')
insert('for(auto &audit:wheelAudit)for(double &field:audit)field=0.;',
 'for(auto &q:probe){for(double &v:q)v=0.;q[0]=q[1]=1.e9;}')
insert('const V road=rimSupport(a.y,Z,radius);','''auto &q=probe[car*4+j];
    q[0]=min(q[0],(h.p+road).z);q[6]++;''')
insert('audit[6]=max(audit[6],-gap);','q[1]=min(q[1],gap);')
insert('audit[2+row.kind-1]+=row.impulse;',
 'probe[car*4+row.wheelIndex][2*row.kind+(row.softness==0.)]+=row.impulse;')
(d/'observed.cpp').write_text(base)
os.environ['VEHICLE_KERNEL']='observed.cpp'
import model as m
probe=m.kernel.export_probe
probe.argtypes=[m.ct.c_void_p]
probe.restype=None
out={'source':hashlib.sha256(src.read_bytes()).hexdigest(),'probe':hashlib.sha256(base.encode()).hexdigest(),'cases':{}}
for tag in sys.argv[1:]:
 a=json.loads((d.parent/tag/'solve.json').read_text())
 dest=m.scratch/('observed-'+tag)
 m.run(dest,**{k:a[k] for k in list(m.default)+['hz','gain','steer','pedal','speed','height']})
 rows=np.zeros((8,7));probe(rows.ctypes.data)
 with np.load(dest/'motion.npz') as observed,np.load(d.parent/tag/'motion.npz') as ref:
  assert set(observed.files)==set(ref.files)
  for k in ref.files:assert np.array_equal(observed[k],ref[k]),(tag,k)
 audit=a['metrics']['mechanical_audit']
 for k,i in [('rim_road_impulse_ns',2),('rim_curb_impulse_ns',4)]:
  np.testing.assert_allclose(rows[:,i:i+2].sum(1),np.ravel(audit[k]),rtol=1.e-9,atol=1.e-8)
 by={}
 for j,v in enumerate(rows):
  by['AB'[j//4]+'.'+('FL','FR','RL','RR')[j%4]]=dict(road_min_m=v[0],near_curb_min_support_m=None if v[1]==1.e9 else v[1],road_compliant_ns=v[2],road_hard_ns=v[3],curb_compliant_ns=v[4],curb_hard_ns=v[5],before_update_samples=int(v[6]))
 out['cases'][tag]=dict(hz=a['hz'],identical=True,wheels=by)
 print(tag,rows[:,0].min(),rows[:,1].min(),rows[:,2:6].sum(0),flush=True)
(d.parent/'evidence/layers.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
