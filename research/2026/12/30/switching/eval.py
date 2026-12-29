from switch import *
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
    print('# 固定回放\n\n限幅合计两套回放，告警为 7200 点速度增长。五项按位置、速度、力、末速方向、比动能比较。另 23 包原样重放，4 个可变格与全表胜出分子相同。\n')
    print('|臂|对照|限幅|告警|探测退步|查询误差变化|纯获益|查询受损|分项退步|严胜|\n|---|---|---:|---:|---:|---:|---:|---:|---|---|')
    line('start','start')
    for a in ('learn1','learn2','learn3','geometry','none'):
        line(a,'start')
    for g in (2,3):
        for b in ('learn'+str(g-1),'cut'+str(g),'reset'+str(g)):line('learn'+str(g),b)
    for b in ('geometry','none'):line('learn3',b)

def moments(f,hz):
    contact=f>0
    segment=(contact&~np.column_stack([np.zeros(len(f),bool),contact[:,:-1]])).cumsum(1)
    return np.column_stack([(f*(segment==1)).sum(1),(f*(segment>1)).sum(1)])/hz

def held(r):
    spec=importlib.util.spec_from_file_location('rig',campaigns[5]/'holdout/plant.py')
    rig=importlib.util.module_from_spec(spec);spec.loader.exec_module(rig)
    x=np.random.default_rng(482194).uniform([.68,.68,.01],[1.32,1.32,.99],(32,3))
    out=dict(x=x.tolist())
    for hz in (4800,9600):
        truth=rig.trace('psi',x,hz)
        data={}
        for name in ('learn1','learn2','learn3','cut3','reset3','none','geometry'):
            model=r['programs'][r['deployed'][name]]
            a=integrate(model,x,hz)[0]
            diff=abs(moments(a['f'],hz)-moments(truth['f'],hz))
            miss=((a['f']>0)!=(truth['f']>0)).sum(1)
            data[name]=dict(impulse=diff.tolist(),switch=miss.tolist(),errors=scores(a,truth).tolist())
        out[str(hz)]=data
    return out

def probe(m,x):
    a,bad,_=integrate(m,x)
    return a,(abs(a['v'])/(1+10*x[:,2,None])).max(1),bad

if __name__=='__main__':
    import contextlib
    start=time.monotonic()
    assert not (R/'eval.json').exists()
    lock=read(R/'lock.json')
    assert lock['code']==sha(D/'switch.py')
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        check.rollout=integrate
        check.test=probe
        check.unpack=lambda m:m
        rows=check.evaluate(lock['rows'])
        extra=held(lock['rows']['21'])
        write(R/'eval.json',dict(rows=rows,held=extra,seconds=time.monotonic()-start,lock=sha(R/'lock.json')))
    with (D/'review/table.md').open('w')as f,contextlib.redirect_stdout(f):
        summarize(rows)
