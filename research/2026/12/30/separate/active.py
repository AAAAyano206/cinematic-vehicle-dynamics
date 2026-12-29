"""Small-sample target calibration after the source-only policies were locked."""
from score import *

def vector(pair,x,clauses):
    a,b=[test(m,x)[0]for m in pair]
    d=policy.features(x,a,b)
    mask=policy.fire(d,clauses)&np.logical_or.reduce([(a[k]!=b[k]).any(1)for k in a])
    return np.column_stack(list(d.values())),mask

def distance(a,b):
    return np.sum((a[:,None,:]-b[None,:,:])**2,axis=2)

def order(x,idx):
    left=idx.tolist();taken=[]
    while left and len(taken)<12:
        if taken:scores_=distance(x[left],x[taken]).min(1)
        else:scores_=np.linalg.norm(x[left,31:],axis=1)
        taken.append(left.pop(int(np.argmax(scores_))))
    return np.array(taken)

def main():
    testset=read(EXP_DIR/'results/test.json')
    src=read(EXP_DIR/'results/frozen.json')
    assert sha(EXP_DIR/'results/frozen.json')==testset['lock']
    out=[]
    for j,(row,train,q,trace,y)in enumerate(cases()):
        if j not in (12,21):continue
        z=testset['rows'][j]
        p=src['sources'][str(z['source'])]['policies']['learn3']
        grid,pair=models(j,row,train)
        x,mask=vector(pair,grid,p);u,allowed=vector(pair,q,p)
        idx=np.flatnonzero(mask)
        for k,m in [('grid',mask),('query',allowed)]:
            r=z[k]
            assert np.flatnonzero(m).tolist()==r['records'][r['keys']['learn3']]['used']
        mean=x.mean(0);std=np.maximum(x.std(0),1e-9)
        x=(x-mean)/std;u=(u-mean)/std
        labels=np.array(z['grid']['deltas'])[:,:3]
        paths=dict(active=order(x,idx),random=np.random.default_rng([7103,j]).permutation(idx)[:12])
        qa,qb=[test(m,q)[0] for m in pair]
        rows=[]
        for n in (4,8,12):
            excluded=np.unique(np.concatenate([v[:n]for v in paths.values()]))
            remain=mask.copy();remain[excluded]=False
            for arm in ('active','random','source','reject'):
                seen=paths.get(arm,np.array([],int))[:n]
                if len(seen):
                    # Only this slice is visible to the classifier.
                    observations=labels[seen]
                    safe=(observations<=0).all(1)&(observations<0).any(1)
                    def predict(t):return safe[distance(t,x[seen]).argmin(1)]
                else:
                    def predict(t):return np.full(len(t),arm=='source')
                accept=remain&predict(x)
                apply=allowed&predict(u)
                deploy={k:np.where(apply[:,None],qb[k],qa[k])for k in qa}
                table=measures(readout(deploy,4800).reshape(2,64,7).repeat(2,0),y)[0]
                base=z['query']['records'][z['query']['keys']['start']]['table']
                good=(labels<=0).all(1)&(labels<0).any(1)
                rec=dict(n=n,arm=arm,seen=seen.tolist(),excluded=excluded.tolist(),remaining=int(sum(remain)),
                         accepted=np.flatnonzero(accept).tolist(),right=int(sum(accept&good)),
                         wrong=int(sum(accept&(labels>0).any(1))),miss=int(sum(remain&good&~accept)),
                         query=np.flatnonzero(apply).tolist(),wins=int(improves(table,base)[1].sum()),
                         worse=(np.array(z['query']['deltas'])[apply]>0).sum(0).tolist(),
                         hash=checksum(deploy),table=table)
                rows.append(rec)
                print(j,n,arm,rec['remaining'],rec['right'],rec['wrong'],rec['miss'],rec['wins'],rec['worse'])
        out.append(dict(target=j,rows=rows))
    return out
if __name__=='__main__':
    t=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        write(EXP_DIR/'results/active.json',dict(rows=main(),lock=sha(EXP_DIR/'results/test.json'),seconds=time.monotonic()-t))
