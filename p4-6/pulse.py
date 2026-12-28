"""Paired bumper load and unloading response. World X, local pads, small angle only."""
from pathlib import Path
import json,sys
import numpy as np
d=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(d.parent/'impact'))
from generate import motion as m,DRIVERS
e=json.loads((d.parent/'impact/events.json').read_text())['7'][0]
pads=[np.array(e['contact_'+a+'_body_m']) for a in 'ab']
def solve(hz):
 dt=1/hz
 times=np.arange(4*hz+1)*dt
 commands=[m.prepare_commands(driver,np.arange(8*hz+1)*dt/2)for driver in DRIVERS]
 states=[m.initialize(driver)for driver in DRIVERS]
 data=[[],[]];diagnostics=[];peak=work=0.
 for i,t in enumerate(times):
    for k,s in enumerate(states):
        steer,*_,loads,_=m.p3.derivative(s,commands[k][0][2*i],0.,0.,details=True)
        data[k].append([t,*s[:6],steer,*s[10:14],s[14],s[16],s[18],*loads])
    arms=[m.rotate(s[2],p)for s,p in zip(states,pads)]
    A,B=[s[:2]+r for s,r in zip(states,arms)]
    depth=B[0]-A[0]
    peak=max(peak,depth)
    # Linear load with a steeper unload line. Retain permanent set.
    rest=.79*peak
    force=max(0.,depth-rest)*490000/.21
    contact=(A+B)/2
    arms=[contact-s[:2]for s in states]
    va,vb=[m.rotate(s[2],s[3:5])+s[5]*m.perp(r)for s,r in zip(states,arms)]
    shear=np.clip((vb[1]-va[1])*34000,-.3*force,.3*force)
    J=dt*np.array([force,shear])
    work+=J@(vb-va)
    diagnostics.append([t,depth,max(rest,depth),force,shear,B[1]-A[1]])
    if i+1==len(times):break
    for k,(s,r)in enumerate(zip(states,arms)):
        imp=(1-2*k)*J
        local=m.rotate(-s[2],imp)
        s[3:5]+=local/m.p3.MASS
        s[5]+=m.cross(r,imp)/m.p3.YAW_INERTIA
        s[15]+=local[0]*.206/2150.
        s[17]+=local[1]*.206/645.
        states[k]=m.integrate(s,*commands[k],2*i,dt)
 a=np.array(diagnostics);on=a[:,3]>0
 report=dict(hz=hz,first=a[on,0].min(),last=a[on,0].max(),peak_m=peak,residual_m=rest,impulse_ns=a[:,3].sum()*dt,shear_ns=a[:,4].sum()*dt,peak_n=a[:,3].max(),work_j=work,peak_pad_slip_m=abs(a[on,5]).max(),gap_at_4m=rest-depth,loaded_frames=int(on[::hz//120].sum()),pitch_deg=np.rad2deg(abs(np.array(data)[:,:,12])).max(axis=1).tolist())
 assert peak<.24 and report['gap_at_4m']>2. and report['loaded_frames']>6
 print(report,flush=True)
 return data,a,report
data,a,r=solve(1200)
_,_,s=solve(2400)
assert abs(r['impulse_ns']-s['impulse_ns'])<15
for k in range(2):np.savetxt(d/('9'+'ab'[k]+'.csv'),data[k],delimiter=',',comments='',header=m.p3.HEADER,fmt='%.9f')
np.savetxt(d/'pulse.csv',a,delimiter=',',comments='',header='time,closure,shortening,force,shear,slip',fmt='%.9f')
(d/'summary.json').write_text(json.dumps([r,s],indent=2)+'\n')
