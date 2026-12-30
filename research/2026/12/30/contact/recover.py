"""Choose a material sensitivity trial by failure and test, without overwriting a baseline."""
import sys,subprocess,json
from pathlib import Path
d=Path(__file__).resolve().parent
def read(name):return json.loads((d/'solver'/name/'solve.json').read_text())
def trial(k):
    n=f'rubber{k}-x1'
    if not (d/'solver'/n).exists():subprocess.run([sys.executable,'-B',str(d/'traction.py'),sys.argv[1],'hullsoft','1',str(k),'matched'],check=True,stdout=subprocess.DEVNULL)
    return read(n)
base=read('nearestsoft1')
abort=read('matched1')
assert abort['inverted_m']<base['inverted_m']-1
seen={}
def measure(k):
    if k in seen:return
    t=trial(k)
    score=(abs(t['events'][2]-base['events'][2])+max(0,base['inverted_m']-t['inverted_m'])+
           2*max(0,t['peak']/base['peak']-1)+abs(t['tilt']-base['tilt']))
    keep=t['events']==base['events'] and t['peak']<=1.01*base['peak'] and t['inverted_m']>=22 and t['set_change']==0
    seen[k]=dict(score=score,events=t['events'],slide=t['inverted_m'],peak_ratio=t['peak']/base['peak'],tilt=t['tilt'],retain=keep)
    (d/'recovery.json').write_text(json.dumps(seen,indent=2)+'\n')
for k in (1,4,16,64,256,400):measure(k)
for step in (64,32,16,8,4,2,1):
    k=min(seen,key=lambda t:seen[t]['score'])
    for v in [k-step,k+step]:
        if 0<v<=400:measure(v)
