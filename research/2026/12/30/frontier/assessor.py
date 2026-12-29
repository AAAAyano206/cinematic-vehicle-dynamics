from closed import *
import contextlib,runpy
def unseen(lock):
    x=np.random.default_rng(991231).uniform([.68,.68,.01],[1.32,1.32,.99],(48,3))
    assert not set(map(tuple,x))&set(map(tuple,flight['x']+flight['validation']+
        read(lab.DEST/'eval.json')['extra']['x']+read(lab.B/'eval.json')['extra']['x']))
    extra={}
    for hz in (4800,9600):
        truth=plant().trace(lab.task,x,hz)
        extra[str(hz)]={}
        cache={}
        for k,rows in lock['rows'].items():
            r=rows[key];result={}
            for name in (*ARMS,'forget','instant'):
                m=r['programs'][r['deployed'][(name if name in ARMS else 'learn')+'3']]
                if name in ('forget','instant'):m=dict(m,gate='reset' if name=='forget' else 'instant')
                h=digest(m)
                if h not in cache:
                    a,bad,_=roll(m,x,hz)
                    cache[h]=dict(h=h,bad=bad,errors=scores(a,truth).tolist(),
                                  miss=int(((a['f']>0)!=(truth['f']>0)).sum()))
                result[name]=cache[h]
            extra[str(hz)][k]=result
    return dict(x=x.tolist(),tests=extra)

def report(results,tag):
    path=RESULT/(tag+'.json')
    verdict={}
    for k,rows in results.items():
        case=rows[int(key)]
        def get(name):return case['models'][case['arms'][name]]
        decisions=[]
        for g in range(1,4):
            a=get('learn'+str(g))
            comp={}
            for name in ['prior' if g==1 else 'learn'+str(g-1)]+[s+str(g)for s in ARMS[1:]]:
                b=get(name)
                def harms(t):return int((np.array(a[t])>b[t]).any(1).sum())
                strict=int(lab.improves(a['table'],b['table'])[1].sum())
                query=harms('errors');grid=harms('griderrors')
                bad=sum(r['models'][r['arms'].get('learn'+str(g),r['arms']['start'])][field]
                    for r in rows for field in ('bad','gridbad'))
                comp[name]=dict(query=query,grid=grid,bad=bad,strict=strict,ok=query==grid==bad==0 and strict==4)
            needed=[list(comp)[0]]+[name+str(g)for name in ('cut','reset','local')]
            decisions.append(dict(comparisons=comp,passed=all(comp[name]['ok']for name in needed)))
        verdict[k]=decisions
    write(RESULT/(tag+'-gate.json'),dict(sha=sha(path),decisions=verdict))
    with (HERE/('review/'+tag+'.md')).open('w')as f,contextlib.redirect_stdout(f):
        print('# 固定对照\n\n全表检查阈值，活动包逐输入比较。两列力误差为查询的均方根误差均值，单位 N。')
        print('\n|条件|代|对照|查询退步 /128|探测退步 /300|越界|严胜 /4|主线|对照|\n|---|---|---|---|---|---|---|---|---|')
        for k,seq in verdict.items():
            case=results[k][int(key)]
            def force(name):return np.mean(np.array(case['models'][case['arms'][name]]['errors'])[:,2])
            for g,v in enumerate(seq,1):
                for name,c in v['comparisons'].items():
                    print(f"|{k}|{g}|{name}|{c['query']}|{c['grid']}|{c['bad']}|{c['strict']}|{force('learn'+str(g)):.5g}|{force(name):.5g}|")

def execute(src,tag,hold):
    assert not (RESULT/(tag+'.json')).exists()
    start=time.monotonic()
    lock=read(RESULT/(src+'.json'))
    assert lock['code']==sha(HERE/(('closed'if src=='lock'else src)+'.py'))
    out,count=lab.fixed(lock)
    extra=unseen(lock) if hold else None
    seconds=time.monotonic()-start
    write(RESULT/(tag+'.json'),dict(rows=out,extra=extra,seconds=seconds,lock=sha(RESULT/(src+'.json')),calls=count))
    report(out,tag)
    print(seconds,count)
if __name__=='__main__':execute('lock','eval',True)
