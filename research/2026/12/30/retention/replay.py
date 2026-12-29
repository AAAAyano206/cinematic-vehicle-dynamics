from pathlib import Path
import runpy
env0=runpy.run_path(str(Path(__file__).with_name('grade.py')))
globals().update({k:v for k,v in env0.items() if not k.startswith('__')})
if __name__=='__main__':
    start=time.monotonic()
    assert not (OUT/'replay.json').exists()
    lock=read(OUT/'phase.json')
    assert lock['code']==sha(HERE0/'phase.py') and lock['parent']==sha(OUT/'lock.json')
    r=lock['rows'][key]
    assert all(digest(m)==k for k,m in r['programs'].items())
    for i in range(3):
        a,b,c=r['runs'][3*i:3*i+3]
        assert a['parent']==b['parent'] and a['seed']==b['seed']
        assert c['parent']==r['deployed']['prior']
        assert all(len(l['trials'])==6 for l in (a,b,c))
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        check.rollout=roll
        check.test=probe
        check.unpack=lambda m:m
        rows=check.evaluate(lock['rows'])
    old0=read(OUT/'eval.json')['rows']
    for i,(a,b)in enumerate(zip(old0,rows)):
        for tag in ('start','prior'):
            assert a['models'][a['arms'].get(tag,a['arms']['start'])]==b['models'][b['arms'].get(tag,b['arms']['start'])]
    write(OUT/'replay.json',dict(rows=rows,seconds=time.monotonic()-start,lock=sha(OUT/'phase.json')))
    with (HERE0/'review/replay.md').open('w')as f,contextlib.redirect_stdout(f):
        summarize(rows)
    print(read(OUT/'replay.json')['seconds'])
