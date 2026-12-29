from ask import *
import runpy
scoring=runpy.run_path(str(P/"judge.py"))
probe,summarize=scoring["probe"],scoring["summarize"]
import contextlib
if __name__=='__main__':
    start=time.monotonic()
    assert not (O/'recheck.json').exists()
    lock=read(O/'short.json')
    assert lock['code']==sha(P/'shorten.py') and lock['parent']==sha(O/'lock.json')
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        check.rollout=checked
        check.test=probe
        check.unpack=lambda m:m
        rows=check.evaluate(lock['rows'])
    prevrows=read(O/'eval.json')['rows']
    for i,(a,b)in enumerate(zip(prevrows,rows)):
        if i!=21:assert a==b
        else:
            for k in ('prior','start'):
                assert a['models'][a['arms'][k]]==b['models'][b['arms'][k]]
    write(O/'recheck.json',dict(rows=rows,seconds=time.monotonic()-start,lock=sha(O/'short.json')))
    with (P/'review/recheck.md').open('w')as f,contextlib.redirect_stdout(f):
        summarize(rows)
    print(read(O/'recheck.json')['seconds'])
    r=rows[21]
    for arm in ('prior','learn1','learn3','cut3','reset3'):
        print(arm,np.mean(r['models'][r['arms'][arm]]['errors'],axis=0))
