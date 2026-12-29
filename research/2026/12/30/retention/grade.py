from pathlib import Path
import runpy,contextlib
env=runpy.run_path(str(Path(__file__).with_name('learn.py')))
globals().update({k:v for k,v in env.items() if not k.startswith('__')})
def probe(m,x):
    a,bad,_=roll(m,x)
    return a,(abs(a['v'])/(1+10*x[:,2,None])).max(1),bad

def observe(lib,x,hz,lock):
    factor=hz//HZ
    # Shared low peak, alternate ordering and an intervening separation.
    plans=np.array(lock['policy'])
    rows,ids=np.unique(np.column_stack([np.tile(np.arange(12),3),plans.T.ravel()]),axis=0,return_inverse=True)
    mat=x[rows[:,0].astype(int)]
    peaks=rows[:,1]
    group=np.repeat(mat,4,axis=0)
    early=np.column_stack([np.full(len(peaks),.01),peaks,np.full(len(peaks),.01),peaks]).ravel()
    late=np.column_stack([np.full(len(peaks),.01),np.full(len(peaks),.01),peaks,np.full(len(peaks),.01)]).ravel()
    bank=lib._PLANTS;entry=bank[task];step=0
    def wrapped(q,v,*args):
        nonlocal step
        q[:]=.008;v[:]=.7
        if step==10*factor:q[:]=early
        if step==28*factor:q[:]=late
        if 40*factor<=step<80*factor:q[3::4]=-.002
        step+=1
        return entry[1](q,v,*args)
    bank[task]=(entry[0],wrapped)
    try:ref=lib.trace(task,group,hz)
    finally:bank[task]=entry
    f=ref['f'][:,100*factor].reshape(-1,4)
    df=f[:,1]-f[:,0]
    candidates=[form(m,peaks)*mat[:,0] for m in lock['curves']]
    return dict(inputs=rows.tolist(),ids=ids.reshape(3,12).tolist(),forces=f.tolist(),
                delta=df.tolist(),pred=np.array(candidates).tolist(),order=float(max(abs(f[:,2]-f[:,1]))),
                separated=float(max(abs(f[:,3]-f[:,1]))))

def held(lock):
    lib=plant();out={}
    x=np.random.default_rng(340219).uniform([.68,.68,.01],[1.32,1.32,.99],(48,3))
    assert not set(map(tuple,x))&set(map(tuple,flight['x']+flight['validation']))
    row=lock['rows'][key]
    for hz in (4800,9600):
        ref=lib.trace(task,x,hz)
        stats={}
        for name in ('learn3','cut3','reset3','reset','instant'):
            m=row['programs'][row['deployed'][name]]
            a,bad,_=roll(m,x,hz)
            stats[name]=dict(bad=bad,errors=scores(a,ref).tolist(),
                switches=((a['f']>0)!=(ref['f']>0)).sum(1).tolist())
        out[str(hz)]=dict(arms=stats,paired=observe(lib,x,hz,lock))
    return dict(x=x.tolist(),tests=out)
def summarize(rows):
    def line(a,b):
        win=bad=alarm=changed=0;loss=np.zeros(5,int);suffer=glo=better=0
        for j,row in enumerate(rows):
            arms=row['arms']
            u,v=[row['models'][arms.get(k,arms['start'])] for k in (a,b)]
            bad+=u['bad']+u['gridbad'];alarm+=u['alarms']
            win+=int(improves(u['table'],v['table'])[1].sum())
            d=np.array(u['errors'])-v['errors']
            loss+=(d>0).sum(0);suffer+=(d>0).any(1).sum()
            better+=((d<0).any(1)&(d<=0).all(1)).sum()
            changed+=sum((d!=0).any(1))
            if u['griderrors'] is not None:glo+=(np.array(u['griderrors'])>v['griderrors']).any(1).sum()
        print(f"|{a}|{b}|{bad}|{alarm}|{glo}|{changed}|{better}|{suffer}|{'/'.join(map(str,loss))}|{win}/96|")
    print('# 固定回放\n\n限幅合计两套回放，告警为 7200 点速度增长。五项按位置、速度、力、末速方向、比动能比较。22 包原样重放，第 21 包在所有非 start 臂冻结，跨代仅第 12 包变化。\n')
    print('|臂|对照|限幅|告警|探测退步|查询误差变化|纯获益|查询受损|分项退步|严胜|\n|---|---|---:|---:|---:|---:|---:|---:|---|---|')
    line('start','start')
    for g in (1,2,3):
        for b in ('prior' if g==1 else 'learn'+str(g-1),'cut'+str(g),'reset'+str(g)):line('learn'+str(g),b)
    for b in ('prior','reset','instant'):
        if b in rows[int(key)]['arms']:line('learn3',b)

if __name__=='__main__':
    start=time.monotonic()
    assert not (OUT/'eval.json').exists()
    lock=read(OUT/'lock.json')
    assert lock['code']==sha(HERE0/'learn.py') and lock['parent']==sha(src) and lock['frozen']==sha(O/'short.json')
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        check.rollout=roll
        check.test=probe
        check.unpack=lambda m:m
        rows=check.evaluate(lock['rows'])
    priorrows=read(O/'recheck.json')['rows']
    for i,(a,b)in enumerate(zip(priorrows,rows)):
        if str(i)!=key and i!=21:assert a==b
        assert a['models'][a['arms']['start']]['hash']==b['models'][b['arms']['start']]['hash']
        if i==21:assert a['models'][a['arms']['learn3']]==b['models'][b['arms']['learn3']]
    extra=held(lock)
    write(OUT/'eval.json',dict(rows=rows,extra=extra,seconds=time.monotonic()-start,lock=sha(OUT/'lock.json')))
    with (HERE0/'review/table.md').open('w')as f,contextlib.redirect_stdout(f):
        summarize(rows)
