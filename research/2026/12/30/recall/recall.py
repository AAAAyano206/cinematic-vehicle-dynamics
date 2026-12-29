from pathlib import Path
import sys
ROOTDIR=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOTDIR.parent/'2026-12-30-flight'))
from check import *
import runtime
import check
ORIGINAL=runtime.pack

def packlag(p):
    table,size=ORIGINAL(p)
    for s,b in enumerate(p):
        if b.get('lags'):
            assert s<2 and not b.get('memory') and len(b['lags'])<=3
            for n,lag in enumerate(b['lags']):
                assert 0<abs(lag)<=144
                table[s,499,n]=lag
    return table,size

def setup_lag(tmp):
    src=(V/'runner.cpp').read_text()
    marker='   double acc=0,f=0;'
    assert src.count(marker)==1
    src=src.replace(marker,'''   for(int h=0;h<3;h++){
     int lag=int(code[6*(stage*500+499)+h]);
     if(lag!=0){
       int t=k-std::abs(lag);
       buf[10+h]=(t<0)?0.:(lag>0?force[i*T+t]/10000.:v[n+t]*.1);
     }
   }
'''+marker)
    cpp=tmp/'lag.cpp';cpp.write_text(src)
    so=tmp/'lag.so'
    subprocess.run(['c++','-std=c++17','-ffp-contract=off','-O3','-fPIC','-shared',str(cpp),'-o',str(so)],check=True)
    load(so);runtime.pack=packlag

def reaction(task):
    data=read(ROOTDIR.parent/'2026-12-30-tangent/results/matched.json')['rows'][task]
    allow={}
    for branch in ('contact','air'):
        t=[r for r in data if r['branch']==branch]
        df=np.array([r['delta_force']for r in t]);da=np.array([r['delta_acc']for r in t])
        allow[branch]=bool(max(abs(df))>1e-6 and max(abs(da))>1e-6)
        if branch=='contact':
            beta=float(df@da/(df@df))
            maxerr=float(max(abs(da-beta*df)))
    return beta,allow,maxerr

def design(x,a,ii,kk,lag=()):
    q=a['q'];v=a['v'];f=a['f']
    X=np.zeros((len(ii),13))
    X[:,:6]=np.column_stack([np.ones(len(ii)),q[ii,kk]/.1,v[ii,kk]*.1,x[ii,0]-1,x[ii,1]-1,x[ii,2]])
    X[:,6]=kk/1536
    X[:,7]=np.maximum.accumulate(q,1)[ii,kk]/.1
    for n,l in enumerate(lag):
        t=kk-abs(l)
        X[:,10+n]=np.where(t>=0,f[ii,t]/10000 if l>0 else v[ii,t]*.1,0.)
    return X

def fit(X,y,terms):
    Z=np.column_stack([compute(t,X)for t in terms])
    scale=np.maximum(np.sqrt((Z**2).mean(0)),1.e-8)
    w=Z/scale
    return np.linalg.solve(w.T@w+np.eye(len(terms))*1.e-4,w.T@y)/scale

def interaction(a,b):
    return (1,a,b,0.)

def family(t):
    if isinstance(t,int):return 'peak' if t==7 else 'instant'
    if t[0]=='lag':return 'delay-force' if t[1]>0 else 'delay-speed'
    return 'peak' if 7 in t[1:3] else 'nonlinear'

def realize(tokens):
    lag=[];terms=[]
    for t in tokens:
        if isinstance(t,tuple) and t[0]=='lag':
            lag.append(t[1]);terms.append(9+len(lag))
        else:terms.append(t)
    return lag,terms

def method(base,x,ref,val,truth,beta,memory):
    # Contact is observed from geometry. Positive force rows fit the unclamped law.
    ii,kk=np.where(ref['q'][:,:-1]>0)
    y=ref['f'][ii,kk]
    pos=y>0
    X=design(x,ref,ii,kk)
    acc=(ref['v'][ii,kk+1]-ref['v'][ii,kk])*HZ
    at=[0,1,2,interaction(1,1),interaction(1,2)]
    aw=fit(X,acc-beta*y,at)
    root=[1,2,interaction(1,1),interaction(1,3),interaction(2,4)]
    lib=[0,3,4,(3,1,0,0.)]+[interaction(j,k)for j in [1,2]for k in range(j,5)]
    lib+=[interaction(1,interaction(1,3)),interaction(1,interaction(1,1))]
    if memory:
        lib.extend([7,interaction(1,7),interaction(2,7),interaction(7,7),(3,7,0,0.)])
        lib.extend([('lag',i)for i in range(-144,145)if i])
    lib=list(dict.fromkeys(lib))
    def column(t):
        if isinstance(t,tuple) and t[0]=='lag':
            l=t[1];z=kk-abs(l)
            return np.where(z>=0,ref['f'][ii,z]/10000 if l>0 else ref['v'][ii,z]*.1,0.)
        return compute(t,X)
    columns={t:column(t)[pos]for t in dict.fromkeys(root+lib)}
    def score(m):
        a,bad,_=rollout(m,val)
        err=scores(a,truth)
        return float(np.mean(err@[10,1,.0001,1,.1])),bad,err
    def model(tokens):
        lag,terms=realize(tokens)
        z=design(x,ref,ii,kk,lag)
        fw=fit(z[pos],y[pos],terms)
        block=dict(terms=at+terms,weights=[[float(t),0.]for t in aw]+[[0.,float(t)]for t in fw],reaction=beta,lags=lag)
        return [block,copy.deepcopy(block)]+base[2:]
    def attempt(parent,hist):
        old,terms=parent
        loss,_,e=score(old)
        lag,sub=realize(terms)
        z=design(x,ref,ii,kk,lag)[pos]
        fw=fit(z,y[pos],sub)
        residual=y[pos]-sum(columns[t]*w for t,w in zip(terms,fw))
        pool=[]
        for t in lib:
            if t in terms:continue
            col=columns[t]
            rank=float(abs(col@residual)/(np.linalg.norm(col)+1e-10))
            pool.append((t,rank,family(t)))
        ranked=sorted(pool,key=lambda a:-a[1]*np.exp(hist.get(a[2],0)))
        candidates=[];seen=set()
        for item in ranked:
            t,gain,op=item
            if op.startswith('delay') and any(abs(t[1]-k)<6 for k in seen):continue
            if op.startswith('delay'):seen.add(t[1])
            candidates.append(item)
            if len(candidates)==6:break
        assert len(candidates)==6
        rec=[];best=loss;winner=parent;idx=None;trial_models=[]
        for t,gain,op in candidates:
            m=model(terms+[t]);trial_models.append(m)
            value,bad,errors=score(m)
            harm=int((errors>e).any(1).sum())
            cost=value+.5*loss*harm/len(val)
            rec.append(dict(term=t,gain=gain,op=op,loss=value,clips=bad,harm=harm,cost=cost,hash=digest(m)))
            if bad==0 and cost<best:best=cost;winner=(m,terms+[t]);idx=len(rec)-1
        h=hist.copy()
        for op in sorted({r['op']for r in rec}):
            h[op]=float(.5*h.get(op,0)+.5*np.mean([np.clip(1-r['cost']/loss,-1,1) if not r['clips']else -1 for r in rec if r['op']==op]))
        shadow=min(range(6),key=lambda i:(rec[i]['clips'],rec[i]['cost']))
        return winner,h,dict(history=hist,pool=digest(pool),parent=digest(old),basis=terms,prior=loss,selected=idx,
            trials=rec,winner=digest(winner[0]),cost=best,shadow=shadow),trial_models[shadow]
    parent=reset=(base,root);history={};best=score(base)[0];logs=[];out={}
    for g in range(1,4):
        cut,_,c,_=attempt(parent,{})
        parent,history,l,shadow=attempt(parent,history)
        assert c['pool']==l['pool']
        fresh,_,r,_=attempt((base,root),{})
        if r['cost']<best:reset=fresh;best=r['cost']
        logs.append(dict(main=l,cut=c,clean=r))
        for key,m in [('learn',parent[0]),('cut',cut[0]),('reset',reset[0]),('shadow',shadow)]:
            out[key+str(g)]=m
    return logs,out

def train():
    out={}
    for key,r in read(F/'results/lock.json')['rows'].items():
        j=int(key)
        camp=campaigns[j//4]
        p=read(camp/'results/predictions.json');row=p['rows'][j%4]
        seed=[s for n in p['seeds']for s in np.random.SeedSequence(n).spawn(2)][j%4]
        a,b,_=inputs(seed)
        _,pair=models(j,row,np.vstack([a,b[:24]]))
        base=pair[0];assert digest(base)==r['base']
        mod=importlib.util.spec_from_file_location('rig',camp/'holdout/plant.py')
        rig=importlib.util.module_from_spec(mod);mod.loader.exec_module(rig)
        x,val=np.array(r['x']),np.array(r['validation'])
        ref=rig.trace(row['task'],x,HZ);truth=rig.trace(row['task'],val,HZ)
        beta,allow,error=reaction(row['task'])
        record=dict(beta=beta,allow=allow,error=error,base=digest(base),deployed={},programs={},runs={})
        for tag in ('instant','memory'):
            logs,arms=method(base,x,ref,val,truth,beta,tag=='memory' and allow['contact'])
            record['runs'][tag]=logs
            for name,m in arms.items():
                record['deployed'][tag+name]=digest(m);record['programs'][digest(m)]=m
            print(j,tag,beta,[(l['main']['selected'],l['main']['trials'][l['main']['shadow']]['term'],round(l['main']['cost'],3))for l in logs])
        out[key]=record
    return out
if __name__=='__main__':
    start=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp));out=train()
        write(ROOTDIR/'results/lock.json',dict(rows=out,seconds=time.monotonic()-start,code=sha(ROOTDIR/'recall.py'),
              source=sha(ROOTDIR.parent/'2026-12-30-tangent/results/matched.json')))
