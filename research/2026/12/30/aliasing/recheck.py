from selectors0 import *
if __name__=='__main__':
    assert not (DEST/'recheck.json').exists()
    start=time.monotonic()
    lock=read(DEST/'protect.json')
    assert lock['parent']==sha(DEST/'lock.json') and lock['code']==sha(U/'protect.py')
    out,n=fixed(lock)
    write(DEST/'recheck.json',dict(rows=out,seconds=time.monotonic()-start,lock=sha(DEST/'protect.json'),calls=n))
    with (U/'review/recheck.md').open('w')as f,contextlib.redirect_stdout(f):table(out)
    print(read(DEST/'recheck.json')['seconds'])
