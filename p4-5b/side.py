"""Search a smaller lead to expose shoulder-to-flank rather than tail-to-nose contact."""
from pathlib import Path
from dataclasses import replace
import numpy as np,sys,json
d=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(d.parent/'motion'))
import generate as m
a,b=m.CASES[6]
out=[]
for lead in [2.15,1.65,1.15,.65,0.]:
 ab=(replace(a,x=lead),b)
 rows,diagnostics,events=m.simulate(ab)
 item=dict(lead=lead,count=len(events),yaw=np.rad2deg(abs(rows[:,:,3])).max(),lateral=float(rows[0,-1,2]-rows[1,-1,2]),times=[x['t'] for x in events[:3]],impulses=[x['jn'] for x in events[:3]])
 print(item,flush=True)
 if lead==2.15:
    for j,key in enumerate("ab"):m.write_csv(d/("10"+key+".csv"),rows[j],diagnostics[j])
    (d/"events.json").write_text(json.dumps({"10":events},indent=2)+"\n")
 out.append(item)
(d/'leads.json').write_text(json.dumps(out,indent=2)+'\n')
off,_,_=m.simulate((replace(a,x=2.15),b),contact=False)
for k in range(2):np.savetxt(d/('10'+'ab'[k]+'-off.csv'),off[k],delimiter=',',comments='',header=m.p3.HEADER,fmt='%.9f')
