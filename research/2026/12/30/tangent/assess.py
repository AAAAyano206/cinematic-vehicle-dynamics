from tangent import *

def events(a):
    q=a['q'];v=a['v']
    enter=(q[:,1:]>0)&(q[:,:-1]<=0)
    returned=(q[:,1:]<0)&(v[:,1:]>=0)&(v[:,:-1]<0)
    return np.column_stack([returned.any(1),enter.sum(1)>1,v[:,-1]>0]).astype(int)

def diff(z):
    r=z.reshape(-1,5)
    return np.column_stack([r[:,0],(r[:,2]-r[:,1])/.002,(r[:,4]-r[:,3])/.1])

def held(lock):
    output={}
    for j,(row,train,q,trace,y)in enumerate(cases()):
        if str(j) not in lock:continue
        key=str(j);r=lock[key];grid,pair=models(j,row,train);base=pair[0]
        x=np.random.default_rng(91503+j).uniform([.68,.68,.03],[1.32,1.32,.97],(24,3))
        old=read(F/'results/lock.json')['rows'][key]
        combined=np.vstack([q,train,grid,old['x'],old['validation']]+[read(ROOTDIR.parent/'2026-12-30-contrast/results'/k)['pulse'][key]['inputs']for k in ('eval.json','second.json')])
        assert not set(map(tuple,x))&set(map(tuple,combined))
        X,A,info=observe(trace,row['task'],base,x,False)
        ref=trace(row['task'],x,HZ)
        truth=diff(A)
        allmodels={r['base']:base,**{k:unpack(m) for k,m in r['programs'].items()}}
        result={}
        for group,xx in [('held',x),('grid',grid),('query',q)]:
            pilot=rollout(base,xx)[0]
            for h,p in allmodels.items():
                assert digest(p)==h
                a,bad,_=rollout(p,xx);prefix(pilot,a)
                trigger=np.zeros(len(xx),bool);first=np.full(len(xx),-1)
                if h!=r['base']:
                    for term in p[2]['terms'][len(base[2]['terms']):]:
                        gate=term[1]
                        assert gate[1]==7 and gate[0]==9
                        mask=(a['q'][:,:-1]<=0)&(a['v'][:,:-1]<0)&(np.maximum.accumulate(a['q'][:,:-1],1)/.1<gate[3])
                        trigger|=mask.any(1);first[trigger]=mask.argmax(1)[trigger]
                    for field in a:
                        assert np.array_equal(pilot[field][~trigger],a[field][~trigger])
                    for i in np.flatnonzero(trigger):
                        for field in a:assert np.array_equal(pilot[field][i,:first[i]+1],a[field][i,:first[i]+1])
                z=dict(first=first.tolist(),clips=bad,hash=checksum(a),events=events(a).tolist())
                if group=='held':
                    pred=diff(predict(p,X))
                    z.update(estimate=pred.tolist(),mae=abs(pred-truth).mean(0).tolist(),
                             wrong=(np.sign(pred)!=np.sign(truth)).sum(0).tolist(),errors=scores(a,ref).tolist())
                result.setdefault(h,{})[group]=z
        output[key]=dict(measure=info,truth=truth.tolist(),reference=events(ref).tolist(),models=result)
    return output
if __name__=='__main__':
    t0=time.monotonic()
    path=ROOTDIR/'results/lock.json'
    lock=read(path)
    assert lock['code']==sha(ROOTDIR/'tangent.py')
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        rows=evaluate(lock['rows'])
        extra=held(lock['rows'])
        write(ROOTDIR/'results/eval.json',dict(rows=rows,held=extra,lock=sha(path),seconds=time.monotonic()-t0))
