"""Only change roof yield, holding wheel geometry and all driving inputs fixed."""
import numpy as np,json,sys,os
os.environ['VEHICLE_KERNEL']='layer128.cpp'
import model as m
from metadata import normalize
r=m.base.parent
rows=[]
for suffix in ('','x2','x4'):
 arm='elastic'+suffix
 control='cushion'+suffix
 a=json.loads((r/control/'solve.json').read_text())
 params={k:a[k] for k in list(m.default)+['steer','gain','speed','height','pedal','hz']}
 params['yield_n']=1.e9
 v=m.run(r/arm,**params)
 normalize(r/arm,'layer128')
 b=json.loads((r/arm/'solve.json').read_text())
 assert [k for k in params if a[k]!=b[k]]==['yield_n']
 assert a['events']==b['events'] and b['roof']==0.
 x=np.load(r/control/'motion.npz');y=np.load(r/arm/'motion.npz')
 t=a['events'][2]
 for f in x.files:assert np.array_equal(x[f][:t],y[f][:t]),f
 assert np.array_equal(x['teacher'][t,:20],y['teacher'][t,:20])
 gap=x['teacher'][:,:6].astype(float)-y['teacher'][:,:6]
 sep=np.linalg.norm(gap[:,:3],axis=1)
 first=int(np.flatnonzero(sep>0)[0])
 assert first>t
 def record(z,data):
  roof=z['roof'][:,0];q=int(roof[:,:,0].max(1).argmax())
  return dict(yield_n=data['yield_n'],max_set_mm=data['roof'],slide_m=data['inverted_m'],plastic_work_j=data['metrics']['work_j'],
     total_vertical_impulse_ns=float(roof[:,:,1].sum()),peak_node_frame=q,peak_node_n=float(roof[:,:,0].max()),max_elastic_mm=data['metrics']['elastic_mm'])
 row=dict(hz=a['hz'],all_arrays_equal_before_window=t,first_pos_diff=first,final_sep_m=sep[-1],max_sep_m=sep.max(),max_roll_diff_deg=np.degrees(abs(gap[:,5])).max(),cushion=record(x,a),elastic=record(y,b))
 rows.append(row);print(row,flush=True)
(r/'evidence/roof-return.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
