from observe import *

def fixed(lock):
    # Cache each fixed reference once across measurement variants.
    cache={}
    prepared=[]
    for row,train0,q,trace,y in cases():
        def ref(task,x,hz,fn=trace):
            token=(fn,task,x.shape,x.tobytes(),hz)
            if token not in cache:cache[token]=fn(task,x,hz)
            return cache[token]
        prepared.append((row,train0,q,ref,y))
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        check.rollout=roll
        check.test=probe
        check.unpack=lambda m:m
        check.cases=lambda:iter(prepared)
        out={k:check.evaluate(v) for k,v in lock['rows'].items()}
    for rows in out.values():
        for a,b in zip(read(SAVE/'replay.json')['rows'],rows):
            for tag in ('start','prior'):
                assert a['models'][a['arms'].get(tag,a['arms']['start'])]==b['models'][b['arms'].get(tag,b['arms']['start'])]
    return out,len(cache)

def held(lock):
    x=np.random.default_rng(470120).uniform([.68,.68,.01],[1.32,1.32,.99],(40,3))
    assert not set(map(tuple,x))&set(map(tuple,flight['x']+flight['validation']+read(SAVE/'eval.json')['x']))
    result={}
    for hz in (4800,9600):
        truth=plant().trace(task,x,hz)
        result[str(hz)]={}
        for scenario,rows in lock['rows'].items():
            r=rows[key];out={}
            for name in (*arms,'forget'):
                m=r['programs'][r['deployed'][('learn'if name=='forget'else name)+'3']]
                if name=='forget':m=dict(m,gate='reset')
                a,bad,_=roll(m,x,hz)
                out[name]=dict(errors=scores(a,truth).tolist(),bad=bad,miss=int(((a['f']>0)!=(truth['f']>0)).sum()))
            result[str(hz)][scenario]=out
    return dict(x=x.tolist(),tests=result)

def table(out):
    print('# 固定回放\n\n仅第 12 包变化。每行比较主线与相应对照，五项任一退步即计数。\n')
    print('|条件|代|对照|查询退步 /128|探测退步 /300|严胜 /4|主线力误差 N|对照力误差 N|\n|---|---|---|---|---|---|---|---|')
    for k,rows in out.items():
        c=rows[int(key)]
        def get(name):return c['models'][c['arms'][name]]
        for g in range(1,4):
            a=get('learn'+str(g))
            for name in ['prior'if g==1 else 'learn'+str(g-1)]+[arm+str(g)for arm in arms[1:]]:
                b=get(name)
                def harms(t):return (np.array(a[t])>b[t]).any(1).sum()
                def force(z):return np.mean(np.array(z['errors'])[:,2])
                strict=improves(a['table'],b['table'])[1].sum()
                print(f"|{k}|{g}|{name}|{harms('errors')}|{harms('griderrors')}|{strict}|{force(a):.6g}|{force(b):.6g}|")
if __name__=='__main__':
    assert not (B/'eval.json').exists()
    start=time.monotonic()
    lock=read(B/'lock.json')
    assert lock['code']==sha(W/'observe.py') and lock['parent']==sha(SAVE/'expand.json')
    out,count=fixed(lock)
    extra=held(lock)
    write(B/'eval.json',dict(rows=out,extra=extra,seconds=time.monotonic()-start,lock=sha(B/'lock.json'),calls=count))
    with (W/'review/table.md').open('w')as f,contextlib.redirect_stdout(f):table(out)
    print(read(B/'eval.json')['seconds'],count)
