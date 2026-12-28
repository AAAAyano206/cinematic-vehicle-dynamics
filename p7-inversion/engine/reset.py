"""Use the original P6 B trajectory with the later curb. Export 42–46."""
from pathlib import Path
import sys,shutil,json,numpy as np
r=Path(__file__).resolve().parents[1];d=r/'dynamics';sys.path.insert(0,str(d))
from avoid import projection_clearance,curb_clearance
from solve import Curb
attrs=json.loads((d/'37metrics.json').read_text())
gap,time=curb_clearance(np.loadtxt(d/'36b.csv',delimiter=',',skiprows=1),Curb(**attrs['curb']))
out=dict(b_curb_clearance_m=float(gap),nearest_s=float(time),cases={})
assert gap>1
for n in range(42,47):
    for k in ('a','b','structure','pulse'):
        src=d/'36b.csv' if k=='b' else d/('37'+k+'.csv') if n==42 or k=='pulse' else r/'matched'/f'{n-5}{k}.csv'
        shutil.copyfile(src,d/f'{n}{k}.csv')
    a,b,s=[np.loadtxt(d/f'{n}{k}.csv',delimiter=',',skiprows=1) for k in ('a','b','structure')]
    start=np.flatnonzero(s[:,11]>0)[0];g=projection_clearance(a[start:],b[start:])
    assert min(g)>.39 and abs(b[:,3]).max()<.5
    out['cases'][n]=dict(minimum_projected_component_gap_m=float(g.min()),t=float(a[start+np.argmin(g),0]),b_peak_yaw_deg=float(np.rad2deg(abs(b[:,3]).max())))
(d/'clear.json').write_text(json.dumps(out,indent=2)+'\n')
