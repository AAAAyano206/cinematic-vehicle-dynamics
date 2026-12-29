from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'2026-12-30-aliasing'))
import selectors0 as lab
import numpy as np
import time,copy,itertools
from selectors0 import read,write,sha,roll,scores,digest,key,flight,plant,root,base
HERE=Path(__file__).resolve().parent
RESULT=HERE/'results'
ARMS=('learn','cut','merge','reset','local','random','blind')
FIELDS={'q':.1,'v':1.,'f':1000.}

def trigger():
    r=read(lab.DEST/'protect.json')['rows']
    updates={k:sum(a['winner']!=a['diag']['incumbent'] for a in x[key]['runs'] if a['arm']=='learn')
             for k,x in r.items() if k.startswith('guard-')}
    assert len(updates)==4 and set(updates.values())=={1}
    return updates

def model(pair):
    return dict(base,powers=[float(pair[0])],weights=[float(pair[1])])

def coords(m):
    return np.array([m['powers'][0],m['weights'][0]])

def directions(trajectories,truth,eps):
    # Fit displacement, speed and contact force separately and jointly.
    A=[];b=[];n=[]
    for k,s in FIELDS.items():
        ref=(truth[k]-trajectories[0][k]).ravel()/s
        J=np.column_stack([((a[k]-trajectories[0][k])/delta/s).ravel()
                           for a,delta in zip(trajectories[1:],eps)])
        A.append(J.T@J);b.append(J.T@ref);n.append(ref@ref)
    options=[]
    for size in (1,2,3):
        for group in itertools.combinations(range(3),size):
            matrix=sum(A[j] for j in group);rhs=sum(b[j]for j in group)
            delta=np.linalg.lstsq(matrix,rhs,rcond=1e-11)[0]
            loss=[float(np.sqrt(max(0.,a+delta@M@delta-2*delta@y)/len(truth['f'].ravel())))
                  for M,y,a in zip(A,b,n)]
            options.append(dict(fields=''.join(list(FIELDS)[j]for j in group),
                                step=delta.tolist(),estimate=loss,rank=sum(loss)))
    return sorted(options,key=lambda x:x['rank'])

def run(data,drift,val,truth,initial):
    archive={root:base};errors={root:initial};cost={root:lab.source['cost'][root]}
    heads={arm:root for arm in ARMS};deploy={'prior':root};logs=[];history=np.empty((0,2))
    for g in range(3):
        current=lab.points(data,g,False,drift)
        parent=heads['learn']
        alpha,cv=lab.vote0(current,history,archive[parent])
        for arm in ARMS:
            start=parent if arm in ('learn','cut','merge','blind') else root if arm=='reset' else heads[arm]
            incumbent=heads[arm] if arm=='reset' else start
            weight={'learn':alpha,'merge':1.}.get(arm,0.)
            seed=8600+g+100*(arm=='reset')
            if arm=='blind':
                anchor=coords(archive[start]);diag={}
            else:
                p,y=lab.mix(lab.points(data,g,arm=='random',drift),history,weight)
                w,v,diag=lab.fit0(p,y)
                anchor=np.array([w,v])
                if arm=='reset':anchor[0]+=np.random.default_rng(seed).uniform(-.012,.012)
            candidates=[];traces=[]
            def evaluate(pair,origin):
                m=model(pair);h=digest(m)
                a,bad,_=roll(m,val)
                archive[h]=m;errors[h]=scores(a,truth)
                cost[h]=float((errors[h]/[.1,1.,1000.,1.,10.]).mean())+1e6*bad
                delta=errors[h]-errors[incumbent]
                candidates.append(dict(h=h,origin=origin,over=bad,harms=(delta>0).sum(0).tolist(),
                                       rows=np.flatnonzero((delta>0).any(1)).tolist()))
                return a
            traces.append(evaluate(anchor,'center'))
            eps=np.maximum(abs(anchor),1.)*1.e-5
            for delta,label in zip(np.diag(eps),('frequency','amplitude')):
                traces.append(evaluate(anchor+delta,label))
            options=directions(traces,truth,eps)
            for entry in options[:3]:
                evaluate(anchor+entry['step'],entry['fields'])
            accepted=[t['h']for t in candidates if not t['over'] and not t['rows']]
            chosen=min([incumbent]+accepted,key=cost.get)
            heads[arm]=deploy[arm+str(g+1)]=chosen
            logs.append(dict(arm=arm,g=g+1,parent=start,incumbent=incumbent,weight=weight,
                seed=seed,vote=cv if arm=='learn' else [],fit=diag,options=options,trials=candidates,winner=chosen))
        history=np.vstack([history,current])
    fixed=copy.deepcopy(lab.prev['rows']['21'])
    fixed['deployed']={k:fixed['deployed']['prior'] for k in deploy}
    return {key:dict(base=lab.source['base'],programs=archive,errors={h:e.tolist()for h,e in errors.items()},
                     cost=cost,deployed=deploy,runs=logs),'21':fixed}

if __name__=='__main__':
    assert not (RESULT/'lock.json').exists()
    now=time.monotonic()
    why=trigger()
    data=read(lab.DEST/'lock.json')['data']
    val=np.array(flight['validation'])
    truth=plant().trace(lab.task,val,lab.HZ)
    initial=scores(roll(base,val)[0],truth)
    assert abs(float((initial/[.1,1.,1000.,1.,10.]).mean())-lab.source['cost'][root])<1e-12
    rows={t+'-'+s:run(d,s=='drift',val,truth,initial)for t,d in data.items()for s in ('clean','drift')}
    write(RESULT/'lock.json',dict(rows=rows,trigger=why,seconds=time.monotonic()-now,code=sha(HERE/'closed.py'),
        parent=sha(lab.DEST/'protect.json'),measurements=sha(lab.DEST/'lock.json')))
    print(read(RESULT/'lock.json')['seconds'])
    for k,r in rows.items():
        m=r[key]
        print(k,[a['winner']!=a['incumbent']for a in m['runs'] if a['arm']=='learn'],
            [round(m['cost'][m['deployed'][arm+'3']],8)for arm in ARMS])
