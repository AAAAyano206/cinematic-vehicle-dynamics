from method import *
def comparisons(rows):
    case=rows[int(key)]
    def get(k):return case['models'][case['arms'][k]]
    print('# 池外生成固定对照\n\n查询和探测分别统计五项中任一退步的输入数。仅列活动包。\n')
    print('|代|对照|查询退步 /128|探测退步 /300|严格胜 /4|主线力误差 N|对照力误差 N|\n|---|---|---:|---:|---:|---:|---:|')
    for g in (1,2,3):
        a=get('learn'+str(g))
        for name in ['prior' if g==1 else 'learn'+str(g-1)]+[t+str(g) for t in ('cut','reset','local','legacy')]:
            b=get(name)
            def harms(k):return (np.array(a[k])>b[k]).any(1).sum()
            def force(m):return np.mean(np.array(m['errors'])[:,2])
            strict=improves(a['table'],b['table'])[1].sum()
            print(f"|{g}|{name}|{harms('errors')}|{harms('griderrors')}|{strict}|{force(a):.6g}|{force(b):.6g}|")
if __name__=='__main__':
    start=time.monotonic()
    assert not (SAVE/'replay.json').exists()
    lock=read(SAVE/'expand.json')
    assert lock['code']==sha(WORK/'expand.py') and lock['parent']==sha(SAVE/'lock.json')
    r=lock['rows'][key]
    for i in range(3):
        a,b,c,d,e=r['runs'][5*i:5*i+5]
        assert a['pool'][:72]==b['pool']==e['pool'][:72]
        assert a['parent']==b['parent']==e['parent'] and c['parent']==r['deployed']['prior']
        for arm in (a,b,c,d,e):
            assert len(arm['trials'])==6
            assert all(digest(arm['pool'][t['i']]['m'])==t['k'] for t in arm['trials'])
    with tempfile.TemporaryDirectory()as tmp:
        setup_lag(Path(tmp))
        check.rollout=roll
        check.test=probe
        check.unpack=lambda m:m
        rows=check.evaluate(lock['rows'])
    for a,b in zip(read(SAVE/'eval.json')['rows'],rows):
        for tag in ('start','prior'):
            assert a['models'][a['arms'].get(tag,a['arms']['start'])]==b['models'][b['arms'].get(tag,b['arms']['start'])]
    write(SAVE/'replay.json',dict(rows=rows,seconds=time.monotonic()-start,lock=sha(SAVE/'expand.json')))
    with (WORK/'review/replay.md').open('w')as f,contextlib.redirect_stdout(f):comparisons(rows)
    print(read(SAVE/'replay.json')['seconds'])
