from jet import *
def start_programs():
    first=read(RESULT/'shadow.json')
    second=read(RESULT/'jet.json')
    def take(r):
        row=r['rows']['21']
        return row['programs'][row['deployed']['learn1']]
    ms=[psi0,take(first),take(second)]
    assert len({digest(m) for m in ms})==3
    return ms,first['observations']['measurements'][0],first['rule']['rule']

def branch(anchor,truth,val):
    a,J=jet(anchor,val)
    choices0,_=choices(anchor,truth,a,J)
    def record(m,a):
        err=scores(a,truth)
        bad=int(((np.abs(np.diff(a['v'],axis=1)*hz)>1e5)|(a['f']>1e6)).any(1).sum())
        return dict(model=m,h=digest(m),cost=float((err/[.1,1.,1000.,1.,10.]).mean())+1e6*bad,
                    bad=bad,errors=err.tolist())
    logs=[record(anchor,a)]
    for option in choices0:
        m=fromvector(anchor,np.array(option['params']))
        logs.append(record(m,roll(m,val)[0]))
    return logs

def choose(inc,trial):
    p=np.array(inc['errors'])
    allowed=[r for r in trial if not r['bad'] and np.all(np.array(r['errors'])<=p)]
    return min([inc,*allowed],key=lambda r:r['cost'])

def evaluate(biased,prior=None):
    ms,raw,old=start_programs()
    val=np.array(psi_inputs['validation'])
    truth=lab.rig().trace('psi',val,hz)
    oldcache=prior['cache'] if prior else {}
    cache=dict(oldcache)
    def action(m):
        h=digest(m)
        if h not in cache:cache[h]=branch(m,truth,val)
        return cache[h]
    records=[]
    for g in range(3):
        z=np.array(raw)[g*8:g*8+8].reshape(-1,3)
        if biased:z[:,2]+=8*np.sin(3*z[:,0])
        m,path=search(z,np.zeros(2))
        proposals=action(m)
        for j,parent in enumerate(ms):
            candidates=action(parent)
            inc=candidates[0]
            best=[choose(inc,t)for t in (proposals,candidates)]
            def fit(m0):
                c,w=m0['terms'][0]
                a,b,h=m0['weights']
                return float(np.linalg.norm(z[:,2]-a-b*z[:,1]-h*np.tanh((z[:,0]-c)/w)))
            fields=[float(np.log(inc['cost'])),float(np.log(fit(m))),float(np.log(fit(parent))),
                    float(np.log(fit(parent)/fit(m))),float(np.linalg.norm(point(parent)-point(m)))]
            assert old['index']==1
            records.append(dict(g=g+1,origin=j,parent=digest(parent),measurement=digest(m),x=fields,
                losses=[b['cost']for b in best],winners=[b['h']for b in best],
                old=int((fields[0]-old['threshold'])*old['sign']>0)))
    return dict(rows=records,cache=cache,new_calls=6*(len(cache)-len(oldcache)))

def regret(rows,policy):
    costs=np.log(np.array([r['losses']for r in rows]))
    regrets=costs[np.arange(len(rows)),policy]-costs.min(1)
    return dict(actions=list(map(int,policy)),mean=float(regrets.mean()),worst=float(regrets.max()),
                mistakes=int(sum(regrets>0)),values=regrets.tolist())

def apply_rule(rows,r):
    return [int((e['x'][r['column']]-r['threshold'])*r['sign']>0)for e in rows]

def fit_policy(rows):
    options=[]
    for col in range(5):
        vals=np.unique([r['x'][col]for r in rows])
        for th in [min(vals)-1,*((vals[1:]+vals[:-1])/2),max(vals)+1]:
            for sign in (-1,1):
                rule=dict(column=col,threshold=float(th),sign=sign)
                stats=regret(rows,apply_rule(rows,rule))
                options.append(dict(rule=rule,stats=stats))
    best=min(options,key=lambda a:(a['stats']['mean'],a['stats']['worst'],a['stats']['mistakes']))
    return dict(best=best,options=options)
def summarize0(rows,rule):
    return {name:regret(rows,pi)for name,pi in {
        'time':[int(r['g']>1)for r in rows],'parent':[1]*len(rows),'measurement':[0]*len(rows),
        'original':[r['old']for r in rows],'new':apply_rule(rows,rule)}.items()}
if __name__=='__main__':
    assert not (RESULT/'causal.json').exists()
    st=time.monotonic()
    archive=evaluate(False)
    learned=fit_policy(archive['rows'])
    scores0=summarize0(archive['rows'],learned['best']['rule'])
    archive.update(fitted=learned,comparison=scores0,seconds=time.monotonic()-st,code=sha(HERE/'causal.py'),
                   parents=[sha(RESULT/(n+'.json'))for n in ('shadow','jet')])
    write(RESULT/'causal.json',archive)
    print(archive['seconds'],archive['new_calls'],learned['best']['rule'])
    for name,r in scores0.items():print(name,r['mean'],r['worst'],r['mistakes'])
