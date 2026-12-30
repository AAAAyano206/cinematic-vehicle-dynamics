"""Prescribed support contact, one missing echo and recontact. Development only."""
from transfer import fixtures,s,D,g
import numpy as np
import json,time

def fixture(m,interval,hz,speed):
    # Numerical relaxation rig: externally prescribe compression, separation and velocity.
    # Only the simulated force difference escapes this fixture.
    n=2*interval+1
    ring=np.zeros(m['d']*hz//4800)
    result=0.
    for k in range(n):
        q=.01 if k in (0,n-1) else -.01
        v=speed if k==0 else 0.
        z=ring[k%len(ring)]
        a,b,c,w=m['force']
        result=max(0.,q*(a+b*q)+c*v+w*z) if q>0 else 0.
        ring[k%len(ring)]=v+m['on']*z if result>0 else m['off']*z
    return result
def run():
    start=time.monotonic()
    f=D/'results/echoid-test.json'
    raw=json.loads(f.read_text())
    rng=np.random.default_rng(987621)
    x=rng.uniform([.65,.65,.03],[1.35,1.35,.98],(48,3))
    results={}
    for case,truth in raw['targets'].items():
        model=raw['records'][case][-1]['winner']
        delta=fixture(truth,model['d'],4800,1)-fixture(truth,model['d'],4800,-1)
        off=delta/(2*model['force'][-1])
        assert abs(off)<1
        candidate=dict(model,off=off)
        row=dict(before=model['off'],estimate=off,actual=truth['off'],measured_difference=delta)
        for hz in (4800,9600):
            def integrate(m):return g.lab.integrate(m,x,hz)[0]
            ref=integrate(truth)
            a,b=[s._scores(integrate(m),ref) for m in (model,candidate)]
            row[str(hz)]=dict(before=a[:,2].mean().item(),after=b[:,2].mean().item(),
                 harms=int((b>a).any(1).sum()),improved=int((b<a).any(1).sum()))
        results[case]=row
        print(case,round(off,6),row['4800'])
    return dict(records=results,seed=987621,seconds=time.monotonic()-start,source=g.sha(f),code=g.sha(D/'pulse.py'))
if __name__=='__main__':
    out=D/'results/pulse.json'
    assert not out.exists()
    out.write_text(json.dumps(run(),allow_nan=False,indent=1)+'\n')
