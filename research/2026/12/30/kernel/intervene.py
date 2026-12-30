"""A public test of identifiability, with no labels available to candidate generators."""
from pathlib import Path
from copy import deepcopy
import importlib,sys,json,time
import numpy as np
from transfer import fixtures,g,s,D

def challenge(name):
    module=importlib.import_module(name)
    parent,targets,_,_=fixtures()
    single=targets['single']
    targets.update(short=dict(single,d=19,on=.23,off=-.16),
                   long=dict(single,d=83,on=.36,off=-.51),
                   sign=dict(single,on=-.23,off=.27),
                   unchanged=parent)
    rng=np.random.default_rng(310275)
    x=rng.uniform([.8,.8,.1],[1.2,1.2,.95],(24,3))
    q=rng.uniform([.64,.64,.03],[1.36,1.36,.97],(48,3))
    assert not set(map(tuple,x))&set(map(tuple,q))
    records={}
    for case,m in targets.items():
        ref=s._rollout(m,x)
        current=deepcopy(parent)
        chain=[]
        for i in range(3):
            receipt=module.propose(deepcopy(current),x.copy(),deepcopy(ref),budget=6)
            assert 1<=receipt['rollouts']<=6
            model=receipt['winner']
            assert g.digest(current)==receipt.get('parent_digest',g.digest(current))
            assert s._exceeded(s._rollout(model,x))==0
            new=s._scores(s._rollout(model,x),ref)
            old=s._scores(s._rollout(current,x),ref)
            assert not (new>old).any()
            chain.append(dict(parent=g.digest(current),winner=model,trials=receipt['rollouts'],
                       cost=receipt['winner_cost'],changed=current!=model))
            current=model
        records[case]=chain
    for case,m in targets.items():
        for rate in (4800,9600):
            def sim(model):return g.lab.integrate(model,q,rate)[0]
            ref=sim(m)
            base=prev=s._scores(sim(parent),ref)
            for rec in records[case]:
                a=sim(rec['winner'])
                z=s._scores(a,ref)
                assert np.isfinite(z).all()
                rec[str(rate)]=dict(force=float(z[:,2].mean()),baseline=float(base[:,2].mean()),
                    harm=int((z>prev).any(1).sum()),vs_root=int((z>base).any(1).sum()),
                    missed=int(((a['f']>0)!=(ref['f']>0)).sum()))
                prev=z
        last=records[case][-1]
        print(case,m['d'],last['winner']['d'],[(round(last[str(h)]['force'],8),last[str(h)]['vs_root'])for h in (4800,9600)],flush=True)
    return dict(records=records,targets=targets,code=g.sha(D/(name+'.py')),runner=g.sha(Path(__file__)))
if __name__=='__main__':
    method=sys.argv[1]
    t=time.monotonic()
    dest=D/'results'/(method+'-test.json')
    assert not dest.exists()
    data=challenge(method)
    dest.write_text(json.dumps(dict(data,seconds=time.monotonic()-t),allow_nan=False,indent=1)+'\n')
