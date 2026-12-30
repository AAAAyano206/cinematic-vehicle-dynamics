"""Only training-stage harms and program differences are exposed to the authors."""
import json,hashlib
from pathlib import Path
def summarize(p):
    raw=p.read_bytes()
    runs=json.loads(raw)
    assert len(runs)==12 and len(set(t['seed']for t in runs))==12
    paired=[];development=[]
    for g in '123':
        n=sum(r['deployed']['full'+g]!=r['deployed']['double'+g]for r in runs)
        paired.append(n)
        group=[l for r in runs for l in r['logs'] if l['key']=='full'+g]
        assert len(group)==12 and all(len(l['trials'])==5 for l in group)
        development.append(dict(generation=g,changed=n,accepted=sum(l['parent']!=r['deployed'][l['key']] for l,r in zip(group,runs)),
            unsafe_trials=sum(bool(t['harmed'] or t['bad'])for l in group for t in l['trials']),
            best_cost=min(l['cost']for l in group),worst_cost=max(l['cost']for l in group)))
    return dict(round=p.stem,source=hashlib.sha256(raw).hexdigest(),paired=paired,development=development)
if __name__=='__main__':
    print(json.dumps(summarize(Path(__file__).parent/'results'/'particles.json')))
