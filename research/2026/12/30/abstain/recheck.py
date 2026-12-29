from assess import *
if __name__=='__main__':
    assert not (B/'recheck.json').exists()
    start=time.monotonic()
    record=read(B/'repeat.json')
    batch=record['batches'][0]
    assert batch['seed']==89100 and record['code']==sha(W/'repeat.py')
    out,n=fixed(batch)
    write(B/'recheck.json',dict(rows=out,calls=n,seconds=time.monotonic()-start,lock=sha(B/'repeat.json')))
    with (W/'review/recheck.md').open('w')as f,contextlib.redirect_stdout(f):table(out)
    print(read(B/'recheck.json')['seconds'])
