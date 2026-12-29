from closed import *
import inspect
ARMS2=(*ARMS,'static')

def features(candidate,incumbent,distance):
    a,b=np.log(np.maximum([candidate,incumbent],1e-18))
    return [float(a),float(b),float(a-b),float(np.log(max(distance,1e-18)))]

def fit_rule(records,excluded):
    examples=[]
    for tag,rows in records.items():
        if tag==excluded:continue
        r=rows[key]
        for g in range(3):
            a,*_,b=r['runs'][7*g:7*g+7]
            assert a['parent']==b['parent']
            h=a['parent'];q=a['trials'][0]['h']
            distance=np.linalg.norm(coords(r['programs'][q])-coords(r['programs'][h]))
            x=features(r['cost'][q],r['cost'][h],distance)
            losses=[r['cost'][z['winner']] for z in (a,b)]
            examples.append(dict(src=tag,g=g,x=x,losses=losses))
    X=np.array([e['x']for e in examples])
    Y=np.log(np.maximum([e['losses']for e in examples],1e-18))
    # Synthesize a one-split program minimizing log regret, including constant programs.
    proposals=[]
    for column in range(X.shape[1]):
        unique=np.unique(X[:,column])
        thresholds=[float(unique.min()-1),*((unique[:-1]+unique[1:])/2),float(unique.max()+1)]
        for th in thresholds:
            for sense in (-1,1):
                sel=((X[:,column]-th)*sense>0).astype(int)
                regret=Y[np.arange(len(Y)),sel]-Y.min(1)
                proposals.append(dict(index=column,threshold=float(th),sign=sense,
                        regret=float(regret.sum()),mismatch=int(sum(regret>0))))
    rule=min(proposals,key=lambda a:(a['regret'],a['mismatch']))
    return dict(excluded=excluded,examples=examples,programs=len(proposals),rule=rule)

def decide(rule,center,parent,archive,cost):
    d=np.linalg.norm(coords(archive[center])-coords(archive[parent]))
    x=features(cost[center],cost[parent],d)
    return x,(x[rule['index']]-rule['threshold'])*rule['sign']>0

def compile_method():
    src=inspect.getsource(run)
    def edit(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    edit('val,truth,initial):','val,truth,initial,rule):')
    edit("('learn','cut','merge','blind')","('learn','cut','merge','blind','static')")
    edit("{'learn':alpha,'merge':1.}","{'learn':alpha,'static':alpha,'merge':1.}")
    edit("    heads=",'''    cache={root:initial_trace}
    heads=''')
    edit("                return a","                cache[h]=a\n                return a")
    edit("            eps=np.maximum",'''            x,use=decide(rule,candidates[0]['h'],start,archive,cost)
            if arm=='static':use=False
            if arm=='blind':use=True
            if use:
                anchor=coords(archive[start])
                traces[0]=cache[start]
            eps=np.maximum''')
    edit('seed=seed,vote=',"seed=seed,inputs=x,parent_center=use,vote=")
    return src

def train_routes(src):
    upstream=read(RESULT/'lock.json')
    archive=upstream['rows']
    assert all(sum(t['winner']!=t['incumbent'] for t in r[key]['runs'] if t['arm']=='learn')==1
               for r in archive.values())
    assert any(t['winner']!=t['incumbent']for r in archive.values() for t in r[key]['runs']if t['arm']=='blind')
    val=np.array(flight['validation'])
    truth=plant().trace(lab.task,val,lab.HZ)
    initial_trace=roll(base,val)[0]
    scope=dict(globals(),ARMS=ARMS2,initial_trace=initial_trace)
    exec(src,scope)
    data=read(lab.DEST/'lock.json')['data']
    rules={tag:fit_rule(archive,tag)for tag in archive}
    rows={}
    for tag,rule in rules.items():
        t,k=tag.split('-')
        rows[tag]=scope['run'](data[t],k=='drift',val,truth,scores(initial_trace,truth),rule['rule'])
    return rows,rules

if __name__=='__main__':
    assert not (RESULT/'route.json').exists()
    start=time.monotonic()
    src=compile_method()
    rows,rules=train_routes(src)
    write(RESULT/'route.json',dict(rows=rows,rules=rules,source=src,seconds=time.monotonic()-start,
        code=sha(HERE/'route.py'),parent=sha(RESULT/'lock.json')))
    print(read(RESULT/'route.json')['seconds'])
    for k,r in rows.items():
        m=r[key]
        print(k,rules[k]['rule'],[(a['parent_center'],a['winner']!=a['incumbent'])for a in m['runs']if a['arm']=='learn'])
