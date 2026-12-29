from selectors0 import *
def held(lock):
    x=np.random.default_rng(972031).uniform([.68,.68,.01],[1.32,1.32,.99],(40,3))
    assert not set(map(tuple,x))&set(map(tuple,flight['x']+flight['validation']+read(B/"eval.json")["extra"]["x"]+read(SAVE/'eval.json')['x']))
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

if __name__=='__main__':
    from verdict import judge0
    assert not (DEST/'eval.json').exists()
    start=time.monotonic()
    lock=read(DEST/'lock.json')
    assert lock['code']==sha(U/'selectors0.py') and lock['parent']==sha(B/'repeat.json')
    out,n=fixed(lock)
    extra=held(lock)
    write(DEST/'eval.json',dict(rows=out,extra=extra,seconds=time.monotonic()-start,lock=sha(DEST/'lock.json'),calls=n))
    with (U/'review/table.md').open('w')as f,contextlib.redirect_stdout(f):table(out)
    judge0()
    print(read(DEST/'eval.json')['seconds'],n)
