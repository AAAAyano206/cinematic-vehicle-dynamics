from freeze import *

def scores(a,ref):
    return np.stack([np.sqrt(((a[k]-ref[k])**2).mean(1)) for k in ('q','v','f')]+[
        np.sign(a['v'][:,-1])!=np.sign(ref['v'][:,-1]),abs(a['v']**2-ref['v']**2).mean(1)*.5],1)

def checksum(a):
    h=hashlib.sha256()
    for k in ('q','v','f'):h.update(np.ascontiguousarray(a[k],dtype='<f8').tobytes())
    return h.hexdigest()

def assess(j,x,models_,truth,policies,y=None):
    runs=[test(m,x)for m in models_]
    assert all(z[2]==0 for z in runs)
    a,b=[z[0]for z in runs]
    d=policy.features(x,a,b)
    effects=np.logical_or.reduce([(a[k]!=b[k]).any(1)for k in a])
    if j not in (12,21):assert not effects.any()
    masks=dict(start=np.zeros(len(x),bool),all=np.ones(len(x),bool),alarm=runs[0][1]>8)
    masks.update({name:policy.fire(d,clauses)for name,clauses in policies.items()})
    errors=[scores(t,truth)for t in (a,b)]
    delta=errors[1]-errors[0]
    bad=(delta[:,:3]>0).any(1);good=(delta[:,:3]<0).any(1)&~bad
    records={};names={}
    for name,mask in masks.items():
        key=digest(np.flatnonzero(mask&effects).tolist())
        names[name]=key
        if key in records:continue
        z={k:np.where(mask[:,None],b[k],a[k])for k in a}
        sel=lambda m:np.flatnonzero(mask&m).tolist()
        out=dict(hash=checksum(z),used=sel(effects),wrong=sel(bad),right=sel(good),
                 missed=np.flatnonzero(~mask&good).tolist(),alarms=int(sum(np.where(mask,runs[1][1],runs[0][1])>8)))
        if y is not None:
            pred=readout(z,4800)
            out['table']=measures(pred.reshape(2,64,7).repeat(2,0),y)[0]
        records[key]=out
    return dict(keys=names,records=records,deltas=delta.tolist(),coordinates=digest(x.tolist()),clips=0)

def main():
    frozen=read(EXP_DIR/'results/frozen.json')
    assert frozen['code']==sha(EXP_DIR/'policy.py')
    old=[read(HERE/f'results/{name}.json')['rows']for name in ('adaptive','onset')]
    rows=[]
    for j,(row,train,q,trace,y)in enumerate(cases()):
        x,pair=models(j,row,train)
        src=21 if j==12 else 12
        pol=frozen['sources'][str(src)]['policies']
        grid=assess(j,x,pair,trace(row['task'],x,4800),pol)
        query=assess(j,q,pair,trace(row['task'],q,4800),pol,y)
        for name,prev in zip(('start','all'),old):
            r=prev[j]
            assert query['records'][query['keys'][name]]['hash']==r['assessed'][r['models']['learn3']]['hash']
        rows.append(dict(task=row['task'],source=src if j in (12,21) else None,grid=grid,query=query))
    return rows

if __name__=='__main__':
    t=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        setup(Path(tmp))
        rows=main()
        write(EXP_DIR/'results/test.json',dict(seconds=time.monotonic()-t,rows=rows,lock=sha(EXP_DIR/'results/frozen.json')))
