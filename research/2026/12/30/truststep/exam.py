from method import *

def active(lock,x,hz,lib):
    r=lock['rows'][key]
    def winner(tag):return r['programs'][r['deployed'][tag]]
    m=winner('learn3')
    choices=lock['policy']['choices']+[[.1,0.]]
    t,dv=schedule(m,x,hz,choices)
    unique,inv=np.unique(np.column_stack([np.tile(np.arange(len(x)),len(choices)),t,dv]),axis=0,return_inverse=True)
    xx=x[unique[:,0].astype(int)]
    ref=lib.trace(task,xx,hz,unique[:,1:])
    outputs={}
    for tag,model in [('learn',m),('forget',dict(m,gate='reset')),('cut',winner('cut3')),('empty',winner('reset3'))]:
        h=digest(model)
        if h in outputs:continue
        a,bad,_=drive(model,xx,hz,unique[:,1].astype(int),unique[:,2])
        outputs[h]=dict(bad=bad,errors=scores(a,ref).tolist(),switches=((a['f']>0)!=(ref['f']>0)).sum(1).tolist())
    return dict(controls=unique.tolist(),mapping=inv.reshape(len(choices),len(x)).tolist(),outputs=outputs,
                learn=digest(m),forget=digest(dict(m,gate='reset')),cut=digest(winner('cut3')),empty=digest(winner('reset3')))

if __name__=='__main__':
    assert not (SAVE/'eval.json').exists()
    start=time.monotonic()
    lock=read(SAVE/'lock.json')
    assert lock['code']==sha(WORK/'method.py') and lock['parent']==sha(OUT/'phase.json')
    x=np.random.default_rng(680402).uniform([.68,.68,.01],[1.32,1.32,.99],(40,3))
    assert not set(map(tuple,x))&set(map(tuple,flight['x']+flight['validation']+read(OUT/'eval.json')['extra']['x']))
    m=lock['rows'][key]
    for hz in (4800,9600):schedule(m['programs'][m['deployed']['learn3']],x,hz,lock['policy']['choices'])
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        check.rollout=roll
        check.test=probe
        check.unpack=lambda m:m
        rows=check.evaluate(lock['rows'])
    for a,b in zip(read(OUT/'replay.json')['rows'],rows):
        for tag in ('start','prior'):
            assert a['models'][a['arms'].get(tag,a['arms']['start'])]==b['models'][b['arms'].get(tag,b['arms']['start'])]
    tests={str(hz):active(lock,x,hz,plant())for hz in (4800,9600)}
    write(SAVE/'eval.json',dict(rows=rows,x=x.tolist(),tests=tests,seconds=time.monotonic()-start,lock=sha(SAVE/'lock.json')))
    with (WORK/'review/table.md').open('w')as f,contextlib.redirect_stdout(f):summarize(rows)
