"""A separate driving input sensitivity experiment. Do not substitute it for fixed-input validation."""
import subprocess,json,numpy as np,sys
from pathlib import Path
d=Path(__file__).resolve().parent
def traj(n):return np.load(d/'solver'/n/'motion.npz')['teacher']
ref=traj('nearestsoft1')
def miss(x):return float(1000*(x[182,1]-ref[182,1]))
def trial(t):
    folder='steer%d-x1'%t
    p=d/'solver'/folder/'solve.json'
    if not p.exists():
        subprocess.run([sys.executable,'-B',str(d/'traction.py'),sys.argv[1],'hullsoft','1','steer%d'%t,'matched'],check=True,stdout=subprocess.DEVNULL)
    q=json.loads(p.read_text())
    sample=traj(folder)
    seen[t]=dict(dy_mm=miss(sample),events=q['events'],slide=q['inverted_m'],peak=q['peak'],roll=q['tilt'],
                 retained=q['inverted_m']>=22 and q['events']==[109,182,339] and q['peak']<1400 and q['set_change']==0)
    (d/'pose.json').write_text(json.dumps(seen,indent=2)+'\n')
    return miss(sample)
seen={}
delta=miss(traj('matched1'))
slope=(trial(500)-delta)/500
assert abs(slope)>1.e-6
root=int(np.clip(round(-delta/slope),-1600,1600))
for offset in [0,-400,400,-200,200,-100,100,-50,50,-25,25]:
    t=root+offset
    if t and t not in seen:trial(t)

# Narrow, independent intervention. Stay within the declared 0.2% input band.
for h in [125,64,32,16,8,4,2,1]:
    def loss(k):
        r=seen[k]
        return abs(r['events'][-1]-339)+max(0.,22.1-r['slide'])+max(0.,r['peak']/1318-1)
    center=min(seen,key=loss)
    for t in [center-h,center+h]:
        if t not in seen and 0<abs(t)<=2000:trial(t)
