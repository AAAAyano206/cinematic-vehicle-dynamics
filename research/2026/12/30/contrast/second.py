from contrast import *

def response(pair,k,i,n):
    low,high=[a['v'][i,k:k+n]for a in pair]
    return np.diff(high-low)*HZ,high-low,.5*((high[-1]**2-high[0]**2)-(low[-1]**2-low[0]**2))

def unseen(lock):
    out={}
    for j,(row,train,q,trace,y)in enumerate(cases()):
        if str(j)not in lock:continue
        r=lock[str(j)]
        grid,pair=models(j,row,train)
        base=pair[0]
        rng=np.random.default_rng(67190+j)
        x=rng.uniform([.68,.68,.03],[1.32,1.32,.97],(24,3))
        prior=read(F/'results/lock.json')['rows'][str(j)]
        assert not set(map(tuple,x))&set(map(tuple,np.vstack([prior['x'],prior['validation'],q,grid,train,read(ROOTDIR/'results/eval.json')['pulse'][str(j)]['inputs']])))
        ref=trace(row['task'],x,HZ)
        valid=(ref['q'][:,:-1]<0)&(ref['v'][:,:-1]<0)
        enter=valid.argmax(1)
        ids=np.array([i for i,t in enumerate(enter) if t+12<1535 and valid[i,t:t+13].all()],dtype=int)
        steps=enter[ids]+12
        u=x[ids]
        kicks=[np.column_stack([steps,np.full(len(ids),s)])for s in (-.5,.5)]
        first=rollout(base,u)[0]['v'][:,1]
        curves={'reference':[trace(row['task'],u,HZ,k)for k in kicks]}
        progs={'start':base}
        for name in ('raw','delta'):
            for g in (1,2,3):
                progs[name+str(g)]=unpack(r['programs'][r['deployed'][name+'learn'+str(g)]])
        clips={}
        for name,p in progs.items():
            both=[replay(p,u,first,k)for k in kicks]
            curves[name]=[v[0]for v in both];clips[name]=[v[1]for v in both]
        records=[]
        for i,k in enumerate(steps):
            t=k+1
            def length(pair):
                return int(np.cumprod(np.logical_and.reduce([a['q'][i,t:t+97]<=0 for a in pair])).sum())
            lengths={name:length(pair)for name,pair in curves.items()}
            n=min(lengths.values())
            rec=dict(idx=int(ids[i]),step=int(k),n=n,lengths=lengths,errors={})
            for name,(a,b) in curves.items():
                assert np.array_equal(a['v'][i,:t],b['v'][i,:t])
                assert np.isclose(b['v'][i,t]-a['v'][i,t],1)
            if n>=2:
                a,v,w=response(curves['reference'],t,i,n)
                valid=abs(a)>1e-8
                for name in progs:
                    b,z,g=response(curves[name],t,i,n)
                    rec['errors'][name]=dict(rmse=float(np.sqrt(np.mean((a-b)**2))),vel=float(np.sqrt(np.mean((v-z)**2))),
                      wrong=int(sum(np.sign(a[valid])!=np.sign(b[valid]))),total=int(sum(valid)),
                      lag=float(abs(abs(a).argmax()-abs(b).argmax())*1000/HZ)if valid.any()else None,work=float(abs(w-g)))
            records.append(rec)
        out[str(j)]=dict(inputs=x.tolist(),eligible=ids.tolist(),records=records,clips=clips)
    return out

if __name__=='__main__':
    t0=time.monotonic()
    file=ROOTDIR/'results/refit.json';lock=read(file)
    assert lock['code']==sha(ROOTDIR/'reweight.py') and lock['source']==sha(ROOTDIR/'results/lock.json')
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp));compile_replay(Path(tmp))
        pulse=unseen(lock['rows'])
        rows,prefixes=fixed(lock['rows'])
        write(ROOTDIR/'results/second.json',dict(seconds=time.monotonic()-t0,rows=rows,prefixes=prefixes,pulse=pulse,lock=sha(file)))
