"""Public structural interventions with no access to the independent systems."""
import numpy as np
import json,time
from pathlib import Path
from copy import deepcopy
import compact,splitfit as s
from regression import grammar as g
D=Path(__file__).parent
def fixtures():
    start=deepcopy(g.psi0)
    single=dict(start,weights=[24.9,-1.9,-42.0],terms=[[-.054,.032]])
    local=dict(single,terms=single['terms']+[[-.022,.007],[-.012,.007]],weights=single['weights']+[8.,-8.])
    delay=dict(single,d=37,on=.56,off=-.27)
    rng=np.random.default_rng(971005)
    train=rng.uniform([.8,.8,.1],[1.2,1.2,.95],(24,3))
    test=rng.uniform([.68,.68,.03],[1.32,1.32,.97],(48,3))
    assert not set(map(tuple,train))&set(map(tuple,test))
    return start,dict(single=single,local=local,delay=delay),train,test
def evaluate(programs):
    start,truth,x,q=fixtures()
    results={}
    for case,m in truth.items():
        ref=s._rollout(m,x)
        block={}
        for name,method in programs.items():
            parent=start
            records=[]
            for i in range(3):
                record=method.propose(parent,x,ref,budget=6)
                assert record['rollouts']<=6
                records.append(dict(parent=g.digest(parent),model=record['winner'],steps=record['rollouts'],
                       trial_cost=record['winner_cost'],modified=g.digest(parent)!=g.digest(record['winner'])))
                parent=record['winner']
            block[name]=records
        results[case]=block
    # No validation signal reaches the fit functions.
    for case,m in truth.items():
        ref=s._rollout(m,q)
        baseline=s._scores(s._rollout(start,q),ref)
        for name,records in results[case].items():
            old=baseline
            for row in records:
                traj=s._rollout(row['model'],q)
                err=s._scores(traj,ref)
                assert np.isfinite(err).all()
                row.update(held=float(np.mean(err/s.UNITS)),force=float(err[:,2].mean()),
                    harms=int((err>old).any(1).sum()),worse_than_start=int((err>baseline).any(1).sum()),bad=s._exceeded(traj))
                old=err
            print(case,name,[(r['modified'],round(r['force'],8),r['harms']) for r in records],flush=True)
    return dict(records=results,targets=truth,train=g.digest(x.tolist()),validation=g.digest(q.tolist()))
if __name__=='__main__':
    st=time.monotonic()
    target=D/'results/transfer.json'
    assert not target.exists()
    data=evaluate(dict(compact=compact,split= s))
    data.update(seconds=time.monotonic()-st,code={f:g.sha(D/f)for f in ('compact.py','splitfit.py','transfer.py')})
    target.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
