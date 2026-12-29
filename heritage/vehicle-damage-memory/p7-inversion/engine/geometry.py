"""Independent SAT checks on normalized 4,801-row export, not every internal step."""
import sys,json,numpy as np
from pathlib import Path
r=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(r/'audit'))
import audit as v
curb=json.loads((r/'dynamics/37metrics.json').read_text())['curb']
curb['bevel']=.615
b=v.read_table(r/'dynamics/36b.csv')[0]
out={}
for n in range(60,64):
    a,s=[v.read_table(r/f'refine/{n}{k}.csv')[0] for k in ('a','structure')]
    t=a['t'];hit=t[np.flatnonzero(s['trip']>0)[0]]
    g=v.geometry(a,b,v.curb_polyhedron(curb),t,{'trip':hit})
    roof=v.check_roof(a,s,t)
    assert roof['header']['loaded_samples_above_road']==0 and g['ab_outer_after_trip']['minimum_signed_sat_gap_m']>0
    assert g['b_curb_outer']['minimum_signed_sat_gap_m']>0
    last=np.flatnonzero(s['force']>0)[-1]
    delta=[float(np.ptp(s[key][last+1:])) for key in ('permanent','door','front','work')]
    assert max(delta)<1e-7 and s['load'][-841:].min()>0
    out[n]=dict(geometry=g,roof=roof,old_spans=delta,curb=v.check_trip(a,curb,s,t),
                ground_frames=int(np.sum(s['load'][:-1:10]>0)),load_tail=float(s['load'][-841:].min()))
    print(n,g['ab_outer_after_trip']['minimum_signed_sat_gap_m'],g['b_curb_outer']['minimum_signed_sat_gap_m'],roof['header'],out[n]['ground_frames'])
(r/'refine/geometry.json').write_text(json.dumps(out,indent=2)+'\n')
