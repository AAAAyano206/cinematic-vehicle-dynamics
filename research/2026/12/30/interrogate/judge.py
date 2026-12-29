from ask import *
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
    line('prior','start')
    for g in (1,2,3):
        for b in ('prior' if g==1 else 'learn'+str(g-1),'cut'+str(g),'reset'+str(g)):line('learn'+str(g),b)
    line('learn3','prior')

def compare(hz,x,policy):
    arms=['active','prior','random']
    settings=[policy['policies'][policy[a]] for a in arms]
    k,r=times(x,hz,settings)
    schedules,inv=np.unique(np.column_stack([np.tile(np.arange(len(x)),len(arms)),k.ravel(),r.ravel()]),
                            axis=0,return_inverse=True)
    inv=inv.reshape(len(arms),len(x))
    idx,trigger,release=schedules.T
    xx=x[idx]
    functions=rig()
    src=inspect.getsource(functions.trace)
    marker='            next_speed[active] += delta_v[active]'
    assert src.count(marker)==1
    ns=dict(vars(functions),release=release)
    exec(src.replace(marker,marker+'\n            next_speed[release==step]+=12.'),ns)
    ref=ns['trace']('psi',xx,hz,np.column_stack([trigger,np.full(len(xx),-12.)]))
    t=window(trigger,hz)
    out={}
    for name,m in [('force',original),('geometry',geom)]:
        a=fast(m,xx,hz,trigger,release)[0]
        e=abs(a['f']-ref['f'])[np.arange(len(xx))[:,None],t]
        out[name]=dict(local=e.mean(1).tolist(),global_errors=scores(a,ref).tolist())
    return dict(arms=arms,schedules=schedules.tolist(),mapping=inv.tolist(),out=out)

def probe(m,x):
    a,bad,_=checked(m,x)
    return a,(abs(a['v'])/(1+10*x[:,2,None])).max(1),bad

if __name__=='__main__':
    import contextlib
    start=time.monotonic()
    assert not (O/'eval.json').exists()
    lock=read(O/'lock.json')
    assert lock['code']==sha(P/'ask.py') and lock['parent']==sha(R/'lock.json')
    x=np.random.default_rng(773310).uniform([.68,.68,.01],[1.32,1.32,.99],(48,3))
    for hz in [4800,9600]:times(x,hz,[lock['policy']['policies'][lock['policy'][k]]for k in ('active','prior','random')])
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        check.rollout=checked
        check.test=probe
        check.unpack=lambda m:m
        rows=check.evaluate(lock['rows'])
    extra={str(hz):compare(hz,x,lock['policy'])for hz in (4800,9600)}
    write(O/'eval.json',dict(rows=rows,extra=extra,x=x.tolist(),seconds=time.monotonic()-start,lock=sha(O/'lock.json')))
    with (P/'review/table.md').open('w')as f,contextlib.redirect_stdout(f):
        summarize(rows)
