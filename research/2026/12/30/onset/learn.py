"""Attribution using an instrumented copy. Deployments run only in the original interpreter."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-12-29-counter'))
from local import scoped
from search import *
import runtime
def setup(tmp):
    global tracefn,setlevel
    so=tmp/'standard.so';build(so);load(so)
    src=(V/'runner.cpp').read_text()
    src=src.replace('int *counts){','int *counts,double *out){').replace('if(std::abs(acc)>1e5 || f>1e6)clipped=true;', '''
   double *r=out+528*i;
   bool clip=std::abs(acc)>1e5 || f>1e6;
   if(!clipped && (clip || (!r[0] && std::abs(vel)>4*(1+10*x[3*i+2])))){
     r[0]=clip?2:1;r[1]=k;r[2]=stage;r[3]=acc;r[4]=f;
     std::copy(buf,buf+512,r+5);
   }
   if(clip)clipped=true;''')
    src='extern "C" { double threshold=4; void level(double t){threshold=t;} }\n'+src.replace('>4*(1+10','>threshold*(1+10')
    cpp=tmp/'trace.cpp';cpp.write_text(src)
    lib=tmp/'trace.so'
    subprocess.run(['c++','-std=c++17','-ffp-contract=off','-O3','-fPIC','-shared',str(cpp),'-o',str(lib)],check=True)
    native=ct.CDLL(str(lib))
    setlevel=native.level
    setlevel.argtypes=[ct.c_double];setlevel.restype=None
    tracefn=native.integrate
    tracefn.argtypes=[ct.c_int]+[ct.c_void_p]*8
    tracefn.restype=ct.c_int

def profile(p,x,level=4):
    setlevel(level)
    x=np.ascontiguousarray(x,dtype=float)
    tab,size=runtime.pack(p)
    out=np.zeros((len(x),528));cnt=np.zeros((len(x),4),np.int32)
    a,rate,bad=test(p,x)
    b=[np.empty_like(a[k])for k in ('q','v','f')]
    n=tracefn(len(x),*[v.ctypes.data for v in (x,tab,size,*b,cnt,out)])
    assert n==bad==sum(out[:,0]==2)
    assert all(np.array_equal(a[k],t)for k,t in zip(('q','v','f'),b))
    targets=np.flatnonzero(out[:,0]==2)
    if len(targets):idx=targets[out[targets,1].argmin()]
    else:idx=int(rate.argmax())
    return (bad,int(sum(rate>8)),float(rate.max())),int(idx),out[idx]

def restore_parent(r,row,val):
    p=program(row,'first')
    for g in range(1,4):
        l=r['logs'][f'learn{g}']
        if l['selected'] is not None:
            t=l['trials'][l['selected']]
            scoped(p,t['stage'],t['term'],t['factor'],val)
        assert digest(p)==l['winner']
    return p

def support(p,val):
    a,bad,_=rollout(p,val)
    q,v,f=a['q'][:,:-1],a['v'][:,:-1],a['f']
    X=np.stack(np.broadcast_arrays(1.,q/.1,v*.1,val[:,0,None]-1,val[:,1,None]-1,val[:,2,None],
         np.arange(1536)/1536,np.maximum.accumulate(q,1)/.1,(np.cumsum(f,1)-f)/480000,
         np.column_stack([np.zeros(len(f)),f[:,:-1]])/10000),2)
    stage=np.where(q>0,v<=0,2+(v>=0).astype(int))
    return a,X,stage

def make(parent,o,X,stage,hist,rng,adaptive=False):
    s=int(o[2]);b=parent[s]
    channel=int(o[4]>1e6 and o[4]/1e6>abs(o[3])/1e5)
    sign=1 if channel else np.sign(o[3] if o[0]==2 else o[7])
    terms=[]
    for j,(t,w) in enumerate(zip(b['terms'],b['weights'])):
        value=float(compute(t,o[None,5:18])[0])
        strength=sign*w[channel]*value
        if strength>0:terms.append((strength,j))
    if not terms:return []
    # Find separators from stage-specific support. Permit quadratic interactions
    # when a single coordinate cannot distinguish the failed state.
    data=X[stage==s]
    if not len(data):data=X.reshape(-1,10)
    feats=list(range(1,10))
    gates=[]
    for level in range(2):
        if level:feats=[(1,j,k,0.) for j in range(1,10) for k in range(1,j+1)]
        for t in feats:
            if adaptive and not {1,2,7,8,9}.intersection([t] if type(t)==int else t[1:3]):continue
            y=compute(t,data);a=float(compute(t,o[None,5:18])[0])
            lo,hi=float(y.min()),float(y.max())
            if a>hi or a<lo:
                edge=hi if a>hi else lo
                gap=abs(a-edge)/(hi-lo+1e-6)
                gates.append((gap,(8 if a>hi else 9,t,0,edge+.25*(a-edge))))
        if len(gates)>=3 and not hist:break
    choices=[]
    for gap,gate in sorted(gates,key=lambda z:-z[0])[:6]:
        for power,j in sorted(terms,reverse=True)[:3]:
            for factor in (.5,1.):
                tag=str((s,channel,gate[1],j,factor))
                n,wins=hist.get(tag,(0,0))
                score=(1+wins)/(2+n)*min(10,gap)**.3*power**.3*rng.uniform(.9,1.1)
                choices.append((score,gate,j,channel,factor,tag,power))
    return sorted(choices,key=lambda z:-z[0])[:6]

def attempt(parent,hist,seed,x,val,adaptive=False):
    before,idx,o=profile(parent,x)
    log=dict(parent=digest(parent),before=before,index=idx,point=x[idx].tolist(),event=o[:18].tolist(),trials=[],selected=None)
    best=before;winner=parent
    if before[:2]!=(0,0):
        a,X,stage=support(parent,val)
        options=[]
        for level in ([4,8,12,16] if adaptive else [4]):
            if level!=4:
                if before[0] or before[2]<=level:break
                _,idx,o=profile(parent,x,level)
            options=make(parent,o,X,stage,hist,np.random.default_rng(seed),adaptive)
            log.setdefault('observations',[]).append(dict(level=level,event=o[:18].tolist(),available=len(options)))
            if options:break
        if adaptive:
            base,rate,_=test(parent,x)
            safe=(rate<=8)
            safe[idx]=False
        for _,gate,j,ch,factor,tag,power in options:
            p=copy.deepcopy(parent);b=p[int(o[2])]
            term=(1,gate,b['terms'][j],0.)
            w=[0.,0.];w[ch]=-b['weights'][j][ch]*factor
            b['terms'].append(term);b['weights'].append(w)
            r,_,_=rollout(p,val)
            ok=all(np.array_equal(a[k],r[k])for k in a)
            stats=profile(p,x)[0]
            rec=dict(tag=tag,term=term,weight=w,contribution=power,unchanged=ok,stats=stats)
            if adaptive:
                testdata,_,_=rollout(p,x)
                disturbed=np.logical_or.reduce([(base[k]!=testdata[k]).any(1)for k in base])
                rec['disturbed']=int(np.sum(disturbed&safe))
                ok=ok and not rec['disturbed']
            n,h=hist.get(tag,(0,0));hist[tag]=[n+1,h+int(ok and stats<before)]
            if ok and stats<best:
                best=stats;winner=p;log['selected']=len(log['trials'])
            log['trials'].append(rec)
    log.update(after=best,winner=digest(winner))
    return winner,log

def run(j,p,x,val,adaptive=False):
    models=dict(start=p);logs={};hist={};best=None
    parent=p
    for g in range(1,4):
        seed=[1481,j,g]
        if g>1:
            models['cut'+str(g)],logs['cut'+str(g)]=attempt(parent,{},seed,x,val,adaptive)
        parent,l=attempt(parent,hist,seed,x,val,adaptive)
        models['learn'+str(g)]=parent;logs['learn'+str(g)]=l
        fresh,h=attempt(p,{},seed,x,val,adaptive)
        logs['clean'+str(g)]=h
        if best is None or h['after']<best[0]:best=h['after'],fresh
        models['reset'+str(g)]=best[1]
    return models,logs,hist

def main(adaptive=False):
    rows=read(D/'results/local.json')['rows']
    out=[]
    for j,(r,(row,xtrain,q,trace,y))in enumerate(zip(rows,cases())):
        val=xtrain[3::4]
        p=restore_parent(r,row,val)
        x=np.unique(np.vstack([l['probe']for l in r['logs'].values()]),axis=0)
        assert len(x)==300
        models,logs,hist=run(j,p,x,val,adaptive)
        ref=trace(row['task'],q,4800)
        assessed={};names={}
        for name,m in models.items():
            k=digest(m);names[name]=k
            if k not in assessed:assessed[k]=measure(m,q,ref,y)
        assert assessed[names['start']]['hash']==r['assessed'][r['models']['learn3']]['hash']
        out.append(dict(task=row['task'],models=names,assessed=assessed,logs=logs,history=hist))
        print(j,row['task'],logs['learn1']['before'],logs['learn3']['after'],len(assessed),flush=True)
    return out

if __name__=='__main__':
    t=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        adaptive='--adaptive' in sys.argv
        result=main(adaptive)
        write(HERE/'results'/('adaptive.json' if adaptive else 'onset.json'),dict(rows=result,seconds=time.monotonic()-t))
