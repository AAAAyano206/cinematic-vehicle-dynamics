from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'2026-12-30-abstain'))
import observe
from assess import *
U=Path(__file__).resolve().parent
DEST=U/'results'

def trigger():
    batches=read(B/'repeat.json')['batches']
    wins=0;spread=[]
    for b in batches:
        r=b['rows']['clean'][key]
        wins+=r['cost'][r['deployed']['local3']]<r['cost'][r['deployed']['random3']]
        spread.append(b['boot']['clean'][0]['sd'])
    assert wins<=len(batches)/2 and np.median(spread)>base['powers'][0]
    return dict(wins=wins,spread=spread)

def design0(x):
    pilot=roll(base,x)[0]['q']
    off=((pilot<=0)&(np.maximum.accumulate(pilot,1)>0)).argmax(1)
    assert np.all(off>0)
    offsets=np.arange(112,481,16)
    pairs=np.array(list(itertools.combinations(range(len(offsets)),2)))
    rng=np.random.default_rng(71812)
    random=rng.integers(len(pairs),size=len(x))
    freqs=np.arange(1.,13.,1.)
    a,b=np.triu_indices(len(freqs),1)
    output={}
    for shift in (24,88):
        t=off+shift
        q=drive(base,x,HZ,t,np.full(len(x),-2.5))[0]['q']
        plans=[]
        for i in range(len(x)):
            if i%8==0:gram=np.zeros((len(freqs),)*2)
            positions=q[i,off[i]+offsets]
            assert max(positions)<0
            z=np.sin(positions[pairs][:,:,None]*freqs)
            G=gram+z.transpose(0,2,1)@z
            # Worst sine separation after eliminating a free scalar amplitude.
            merit=(1-G[:,a,b]**2/(G[:,a,a]*G[:,b,b])).min(1)
            best=int(merit.argmax());gram=G[best]
            for idx in (best,random[i]):
                plans.append([i,int(t[i]),*(off[i]+offsets[pairs[idx]]).tolist(),float(merit[idx])])
        output[str(shift)]=plans
    return output

def measure0(plans,x,truth):
    shared=np.random.default_rng(60710).normal(0,.4,(24,2))
    data={}
    for name,rows in plans.items():
        arr=np.array(rows)[:,:4].astype(int)
        assert np.array_equal(arr[::2,1],arr[1::2,1])
        ref=truth(task,x,HZ,np.column_stack([arr[::2,1],np.full(len(x),-2.5)]))
        i=arr[:,0,None];t=arr[:,2:4]
        assert (ref['q'][i,t]<0).all() and (ref['f'][i,t]==0).all()
        p=ref['q'][i,t];acc=(ref['v'][i,t+1]-ref['v'][i,t])*HZ
        data[name]=dict(plans=rows,p=p.tolist(),acc=acc.tolist(),noise=np.repeat(shared,2,0).tolist())
    return data

def profile(p,y,grid):
    z=np.sin(grid[:,None]*p)
    b=(z@y)/(z*z).sum(1)
    return np.linalg.norm(z*b[:,None]-y,axis=1),b

def fit0(p,y):
    grid=np.linspace(.25,15.,591)
    loss,b=profile(p,y,grid)
    minima=np.flatnonzero((loss<=np.r_[np.inf,loss[:-1]])&(loss<=np.r_[loss[1:],np.inf]))
    idx=minima[loss[minima].argmin()]
    fine=np.linspace(max(.25,grid[idx]-.025),min(15.,grid[idx]+.025),101)
    e,coef=profile(p,y,fine);j=e.argmin()
    return float(fine[j]),float(coef[j]),dict(minima=grid[minima].tolist(),loss=loss[minima].tolist(),best=float(e[j]))

def propose0(m,p,y,seed):
    w,b,diag=fit0(p,y)
    cand=np.clip(w+np.r_[0.,np.random.default_rng(seed).uniform(-.012,.012,5)],.25,15.)
    _,coef=profile(p,y,cand)
    return [dict(m,powers=[float(f)],weights=[float(b)])for f,b in zip(cand,coef)],diag

def vote0(now,old,m):
    if not len(old):return 0.,[]
    vals=[]
    for weight in (0.,.25,1.):
        losses=[]
        for i in range(8):
            mask=np.arange(16)//2==i
            p,y=mix(now[~mask],old,weight)
            w,b,_=fit0(p,y)
            losses.append(float(np.mean((np.sin(now[mask,0]*w)*b-now[mask,1])**2)))
        vals.append(dict(weight=weight,losses=losses,mean=float(np.mean(losses))))
    return min(vals,key=lambda a:a['mean'])['weight'],vals

def generate(data,val,truth):
    observe.propose=propose0;observe.vote=vote0
    return {t+'-'+k:train(d,k=='drift',val,truth)for t,d in data.items() for k in ('clean','drift')}

if __name__=='__main__':
    assert not (DEST/'lock.json').exists()
    start=time.monotonic()
    reason=trigger()
    x,val=np.array(flight['x']),np.array(flight['validation'])
    trace=plant().trace
    data=measure0(design0(x),x,trace)
    rows=generate(data,val,trace(task,val,HZ))
    write(DEST/'lock.json',dict(rows=rows,data=data,trigger=reason,seconds=time.monotonic()-start,
            parent=sha(B/'repeat.json'),code=sha(U/'selectors0.py')))
    print(read(DEST/'lock.json')['seconds'])
    for name,r in rows.items():
        row=r[key]
        print(name,[a['weight']for a in row['runs']if a['arm']=='learn'],[round(row['cost'][row['deployed'][arm+'3']],6)for arm in arms])
