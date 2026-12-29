from pathlib import Path
import sys
FOLDER=Path(__file__).resolve().parent
sys.path.insert(0,str(FOLDER.parent/'2026-12-30-separate'))
from active import *
from metricfit import events,train,nearest
import metricfit

def inputs_for(pair,x):
    a,b=[test(m,x)[0]for m in pair]
    d=policy.features(x,a,b)
    z=np.column_stack([*d.values(),events(a),events(b),events(b)-events(a)])
    return z,np.logical_or.reduce([(a[k]!=b[k]).any(1)for k in a]),np.sign(a['v'][:,-1])==np.sign(b['v'][:,-1])

def fitting(j,pair,grid,observations):
    z,mask,_=inputs_for(pair,grid)
    mean=z.mean(0);scale=np.maximum(1e-9,z.std(0));x=(z-mean)/scale
    idx=np.flatnonzero(mask)
    paths={'active':order(x[:,:45],idx),'random':np.random.default_rng([7103,j]).permutation(idx)[:12]}
    record=dict(mean=mean.tolist(),scale=scale.tolist(),exclude=np.unique(np.concatenate(list(paths.values()))).tolist())
    for name,path in paths.items():
        parent=None;hist=np.zeros(6);logs=[]
        for n in (4,8,12):
            seen=path[:n]
            v=observations[seen]
            y=(v<=0).all(1)&(v<0).any(1)
            step,hist=train(x[seen],y,parent,hist)
            clean,_=train(x[seen],y,None,np.zeros(6))
            parent=step['options'][step['picked']]['code']
            logs.append(dict(seen=seen.tolist(),labels=y.astype(int).tolist(),step=step,clean=clean))
        record[name]=logs
    return record

def fit_all():
    src=read(EXP_DIR/'results/test.json')
    out={}
    for j in (12,21):
        p=read(campaigns[j//4]/'results/predictions.json')
        seed=[s for n in p['seeds']for s in np.random.SeedSequence(n).spawn(2)][j%4]
        x,pool,_=inputs(seed)
        grid,pair=models(j,p['rows'][j%4],np.vstack([x,pool[:24]]))
        r=src['rows'][j]['grid']
        assert digest(grid.tolist())==r['coordinates']
        out[str(j)]=fitting(j,pair,grid,np.array(r['deltas']))
    return out

if __name__=='__main__':
    t=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        out=fit_all()
        write(FOLDER/'results/lock.json',dict(logs=out,seconds=time.monotonic()-t,
           code=[sha(FOLDER/n) for n in ('metricfit.py','study.py')],data=sha(EXP_DIR/'results/test.json')))
