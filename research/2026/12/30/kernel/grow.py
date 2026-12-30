"""Grow basis functions with identical six-rollout budgets; fixed scores are read separately."""
from regression import grammar as g
from pathlib import Path
import importlib,sys,time,json
import numpy as np
d=Path(__file__).parent
def run(name):
    start=time.monotonic()
    operator=importlib.import_module(name)
    file=d/'results'/(name+'.json')
    assert not file.exists()
    x=np.array(g.psi_inputs['validation'])
    truth=g.lab.rig().trace('psi',x,g.hz)
    programs={g.digest(g.psi0):g.psi0}
    deployed={'start':g.digest(g.psi0)}
    log=[]
    for gen in range(1,4):
        for arm in ('full','double','reset','local','jet'):
            prior='start' if gen==1 or arm=='reset' else (arm if arm in ('local','jet') else 'full')+str(gen-1)
            anchor=programs[deployed[prior]]
            if arm=='jet':
                steps=g.branch(anchor,truth,x)
                result=g.choose(steps[0],steps)
                record=dict(winner=result['model'],winner_cost=result['cost'],rollouts=len(steps),trials=steps)
            else:
                record=operator.propose(anchor,x,truth,budget=6)
            m=record['winner']
            programs[g.digest(m)]=m
            key=arm+str(gen)
            deployed[key]=g.digest(m)
            log.append(dict(key=key,prior=prior,attempt=record))
            print(key,len(m['terms']),record['rollouts'],record['winner_cost'],flush=True)
    file.write_text(json.dumps(dict(deployed=deployed,programs=programs,log=log,seconds=time.monotonic()-start,
       code=g.sha(d/(name+'.py')),runner=g.sha(Path(__file__))),allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(sys.argv[1])
