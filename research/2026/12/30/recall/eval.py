from recall import *

def history(trace,task,x,t):
    bank=trace.__globals__['_PLANTS'];entry=bank[task];step=0
    def wrapped(q,v,*args):
        nonlocal step
        q[step==t]=.008;v[step==t]=.7
        step+=1
        return entry[1](q,v,*args)
    original=trace(task,x,HZ)
    bank[task]=(entry[0],wrapped,*entry[2:])
    try:ref=trace(task,x,HZ)
    finally:bank[task]=entry
    for k in ref:
        sel=np.arange(ref[k].shape[1])<t[:,None]
        assert np.array_equal(ref[k][sel],original[k][sel])
    return ref

def observed(m,x,ref,t):
    b=m[0]
    idx=np.arange(len(t));X=design(x,ref,idx,t,b.get('lags',[]))
    X[:,8]=(np.cumsum(ref['f'],1)[idx,t-1])/480000
    X[:,9]=ref['f'][idx,t-1]/10000
    mem=b.get('memory',[])
    if mem:
        h=np.zeros((len(t),3))
        for k in range(max(t)):
            q=ref['q'][:,k]/.1;v=ref['v'][:,k]*.1;f=ref['f'][:,k]/10000
            sig=[q,v,np.maximum(0,q),np.maximum(0,-q),abs(v),f,(q>0).astype(float),np.maximum(0,v),np.maximum(0,-v),*h.T]
            for z,(feat,rate,gate,w)in enumerate(mem):
                signal=sig[feat]+w[0]*q+w[1]*v+w[2]*f
                h[:,z]+=rate*(signal*[True,q>0,q<=0,v<=0][gate]-h[:,z])*(k<t)
        X[:,10:]=h
    values=np.column_stack([compute(z,X)for z in b['terms']])@np.array(b['weights'])
    f=np.maximum(0,values[:,1])
    acc=values[:,0]+b.get('reaction',0)*f
    return f,acc

def extra(lock):
    out={}
    for j,(row,train,q,trace,y)in enumerate(cases()):
        if str(j)not in lock:continue
        r=lock[str(j)]
        grid,pair=models(j,row,train)
        rng=np.random.default_rng(31071+j)
        x=rng.uniform([.68,.68,.03],[1.32,1.32,.97],(24,3))
        old=read(F/'results/lock.json')['rows'][str(j)]
        assert not set(map(tuple,x))&set(map(tuple,np.vstack([old['x'],old['validation'],q,grid,train])))
        target=trace(row['task'],x,HZ)
        hx=np.repeat(x,2,0);hx[:,2]=np.tile([.15,.85],len(x))
        t=np.repeat(rng.integers(80,900,len(x)),2);idx=np.arange(len(t))
        ref=history(trace,row['task'],hx,t)
        assert np.all(ref['v'][idx,t]==.7) and np.all(ref['q'][idx,t]==.008)
        trueF=ref['f'][idx,t];trueA=(ref['v'][idx,t+1]-.7)*HZ
        def diff(z):return z[1::2]-z[::2]
        items={}
        for h,m in {r['base']:pair[0],**{k:unpack(v)for k,v in r['programs'].items()}}.items():
            pred,bad,_=rollout(m,x)
            ff,aa=observed(m,hx,ref,t)
            pilot=rollout(pair[0],x)[0]
            assert np.array_equal(pred['v'][:,1],pilot['v'][:,1])
            delta_v=m[0].get('reaction',0)*ff/HZ
            items[h]=dict(pairF=ff.tolist(),pairA=aa.tolist(),maeF=float(abs(diff(ff)-diff(trueF)).mean()),
                    maeA=float(abs(diff(aa)-diff(trueA)).mean()),feedback=delta_v.tolist(),clips=bad,
                    errors=scores(pred,target).tolist(),impulse_error=((pred['f']-target['f']).sum(1)/HZ).tolist(),
                    wrong_direction=int(sum(np.sign(pred['v'][:,-1])!=np.sign(target['v'][:,-1]))),
                    hash=checksum(pred))
        out[str(j)]=dict(x=x.tolist(),steps=t.tolist(),truthF=trueF.tolist(),truthA=trueA.tolist(),records=items)
    return out
if __name__=='__main__':
    now=time.monotonic()
    path=ROOTDIR/'results/lock.json'
    lock=read(path)
    assert lock['code']==sha(ROOTDIR/'recall.py')
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        rows=evaluate(lock['rows'])
        held=extra(lock['rows'])
        write(ROOTDIR/'results/eval.json',dict(rows=rows,held=held,lock=sha(path),seconds=time.monotonic()-now))
