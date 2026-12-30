"""Closed loop on measured motion. A failed slide must not be traded for a smaller gap."""
from pathlib import Path
import sys, json, subprocess
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'solver'))
import run
def loop():
    trials=json.loads((d/'solver/trials.json').read_text())
    ref,fast=[next(t for t in trials if t['preset']==p) for p in ('control','roof')]
    assert fast['inverted_m']<ref['inverted_m']
    lo,hi=1.,fast['constraints']['roof_stiffness_ratio']
    scores=[]
    for i in range(5):
        ratio=(lo+hi)/2
        key=f'test{i}'
        path=d/'solver'/key/'solve.json'
        settings=(0.,0.,fast['constraints']['roof_knee_m'],ratio,0.)
        if not path.exists():
            subprocess.run([sys.executable,'-B',__file__,key,*map(str,settings)],check=True)
        t=json.loads(path.read_text())
        assert tuple(t['constraints'].values())==settings
        ok=t['events']==ref['events'] and t['inverted_m']>=ref['inverted_m']-.1
        if ok:lo=ratio
        else:hi=ratio
        scores.append(dict(key=key,ratio=ratio,slide=t['inverted_m'],ok=ok,roof_mm=t['metrics']['geometry']['roof']['min_mm']))
    best=max((s for s in scores if s['ok']),key=lambda s:s['roof_mm'],default=None)
    (d/'search.json').write_text(json.dumps(dict(rounds=scores,selected=best),indent=2)+'\n')
if __name__=='__main__':
    if len(sys.argv)==1:loop()
    else:
        name=sys.argv[1]
        assert name in [f'test{i}' for i in range(5)]
        run.PRESETS[name]=tuple(map(float,sys.argv[2:]))
        run.run(name,4800,name)
