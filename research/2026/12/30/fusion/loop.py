"""Measure each trial, then refine around the nondominated driving and compliance interventions."""
import json,sys,subprocess,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
d=Path(__file__).resolve().parent
def trial(pair):
    s,g=pair
    tag=f'drive{s}_{g}'
    root=d/'solver'/(tag+'1')
    if tag=='drive48000_-24000':return dict(tag=tag,cost=1e6,blocked='roof refinement safety abort')
    if not root.exists():
        proc=subprocess.run([sys.executable,'-B',d/'engine.py',sys.argv[1],tag,'1'],stdout=subprocess.DEVNULL)
        if proc.returncode: return dict(tag=tag,cost=1e6,blocked=proc.returncode)
    r=json.loads((root/'solve.json').read_text())
    x=np.load(root/'motion.npz')['teacher']
    e=r['events']
    cost=sum(abs((i if i is not None else 480)-j) for i,j in zip(e,[109,182,339]))+max(0,22.10-r['inverted_m'])*2+abs(r['tilt']-179)*.25+max(0,r['peak']/1320-1)*2
    return dict(tag=tag,cost=cost,events=e,slide=r['inverted_m'],peak=r['peak'],tilt=r['tilt'],miss=float(x[182,1]+.83756191),frozen=r['set_change']==0)
trials={}
with ThreadPoolExecutor(3) as pool:
    def measure(points):
        pts=sorted(set((int(s),int(g)) for s,g in points if abs(s)<=50000 and abs(g)<=100000)-trials.keys())
        trials.update(zip(pts,pool.map(trial,pts)))
        (d/'loop.json').write_text(json.dumps(sorted(trials.values(),key=lambda r:r['cost']),indent=2)+'\n')
    measure([(x,0) for x in (0,12000,24000,36000,48000)]+[(0,g) for g in (-60000,-30000,30000,60000)])
    for size in (8000,4000,1600,600,200,80,30):
        a,b=min(trials,key=lambda p:trials[p]['cost'])
        measure([(a+size*i,b+2*size*j) for i,j in [(1,0),(-1,0),(0,1),(0,-1),(-1,1),(1,-1)]])
        if min(t['cost'] for t in trials.values())<.2:break
