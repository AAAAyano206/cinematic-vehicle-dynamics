"""Independent fixed replay of newly synthesized physical deployments."""
from pathlib import Path
import json,sys,time
import numpy as np
import regression as bridge
g=bridge.grammar
def check(path):
    src=Path(path)
    target=src.with_name(src.stem+'-fixed.json')
    assert not target.exists()
    t=time.monotonic()
    data=json.loads(src.read_text())
    programs=data['programs']
    names=data['deployed']
    assert all(g.digest(m)==h for h,m in programs.items())
    assert all(h in programs for h in names.values())
    source,counts,scores,old=bridge.replay(programs)
    def compare(a,b):
        left,right=scores[names[a]],scores[names[b]]
        def harmed(key):
            return np.flatnonzero((np.array(left[key])>np.array(right[key])).any(1)).tolist()
        q=harmed('errors');p=harmed('griderrors')
        wins=int(g.lab.improves(left['table'],right['table'])[1].sum())
        bad=sum(s['bad']+s['gridbad'] for s in [left,*old])
        return dict(parent=b,query=q,probes=p,strict=wins,bad=bad,
                    passed=not(q or p or bad) and wins==4)
    comparisons={}
    for i in (1,2,3):
        a='full'+str(i)
        baselines=['full'+str(i-1) if i>1 else 'start']+[k for k in names if k!=a and k.endswith(str(i))]
        comparisons[a]=[compare(a,b) for b in baselines]
        print(a,[(v['parent'],len(v['query']),len(v['probes']),v['strict'])for v in comparisons[a]])
    result=dict(parent=g.sha(src),clock=g.sha(Path(__file__)),frozen=source,counts=counts,
       comparisons=comparisons,errors={k:np.mean(scores[h]['errors'],axis=0).tolist() for k,h in names.items()},
       seconds=time.monotonic()-t)
    target.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':check(sys.argv[1])
