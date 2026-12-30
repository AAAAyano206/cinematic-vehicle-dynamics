"""Replay a reviewed method module against strictly forward development pools."""
from pathlib import Path
import numpy as np
import sys,json,hashlib,time,importlib,re
import critic,simple
D=Path(__file__).resolve().parent
F=D.parent/'2026-12-30-frontier'/'results'
out=D/'results'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def arrays(env):
    x=np.concatenate([e['x']for e in env])
    y=np.log(np.concatenate([e['costs']for e in env]))
    return x,y-y.min(1,keepdims=True)
def actions(module,m,x):
    act=module.predict(json.loads(json.dumps(m,allow_nan=False)),x.copy())
    assert act.shape==(len(x),) and np.isin(act,[0,1]).all()
    return act.astype(int)
def stats(a,r):
    y=r[np.arange(len(a)),a]
    return dict(mean=float(y.mean()),tail=float(y.max()),bad=int(sum(y>0)),actions=a.tolist())
def run(name):
    assert re.fullmatch('[a-z][a-z0-9]*',name)
    module=importlib.import_module(name)
    t=time.monotonic()
    target=out/(name+'.json')
    assert not target.exists()
    source=F/'grammar.json'
    data=json.loads(source.read_text())
    pools=[]
    for j in range(3):
        pool={e['index']:e for key in ['random','active']for e in data[key][8*j:8*j+8]}
        pools.append([pool[k]for k in sorted(pool)])
    assert [len(p)for p in pools]==[14,15,14]
    arms=['full','noquery','nofit','double','reset','plain']
    history={a:[] for a in arms}
    train={a:[] for a in arms}
    fixed=arrays(data['active'])[0]
    manifest=dict(grammar_sha256=sha(source),policies={})
    records=[]
    for j,pool in enumerate(pools):
        rng=np.random.default_rng(730+j)
        x,_=arrays(pool)
        jitter=rng.random(len(pool))
        vote=(x[:,0]<data['original']['threshold']).astype(int)
        votes=[vote,np.ones(len(x))]
        if j:
            votes.append(actions(module,history['full'][-1],x))
        def select(v):
            uncertainty=np.var(v,axis=0).reshape(-1,3).sum(axis=1)
            order=np.lexsort((jitter,-uncertainty))
            return list(map(int,np.r_[order[:4],np.random.default_rng(482+j).choice(order[4:],4,replace=False)]))
        active,static=select(votes),select(votes[:2])
        row={}
        for arm in arms:
            ids=active if arm in ('full','nofit') else static
            batch=[pool[i]for i in ids]
            train[arm]+=batch
            subset=batch if arm=='reset' else train[arm]
            X,R=arrays(subset)
            prior=history[arm][-1] if j and arm in ('full','noquery') else None
            mod=simple if arm=='plain' else module
            m=mod.fit(X.copy(),R.copy(),json.loads(json.dumps(prior)))
            history[arm].append(m)
            manifest['policies'][name+arm+str(j+1)]=actions(mod,m,fixed).tolist()
            test={}
            if j<2:
                T,L=arrays(pools[j+1])
                test=stats(actions(mod,m,T),L)
            row[arm]=dict(indices=[b['index']for b in batch],model=m,forward=test)
        X,R=arrays(train['full'])
        diag=critic.diagnose(X,R,actions(module,history['full'][-1],X),actions(module,history['double'][-1],X))
        records.append(dict(arms=row,diagnostic=diag))
        print(j+1,[(a,round(b['forward'].get('mean',0),4))for a,b in row.items()],diag['next_request']['kind'],flush=True)
    files=[D/(s+'.py')for s in (name,'simple','critic','loop')]
    result=dict(code={p.name:sha(p)for p in files},records=records,seconds=time.monotonic()-t,**manifest)
    target.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(sys.argv[1])
