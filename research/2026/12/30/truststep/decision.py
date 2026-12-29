"""Compute vetoes offline. No independent-task release is performed here."""
from method import *
def test(label,name):
    d=read(SAVE/(label+'.json'))
    lock=read(SAVE/(name+'.json'))
    assert d['lock']==sha(SAVE/(name+'.json'))
    stats=[]
    for gen in range(1,4):
        results={}
        competitors=['prior' if gen==1 else 'learn'+str(gen-1),'cut'+str(gen),'reset'+str(gen)]
        if name=='expand':competitors.append('local'+str(gen))
        for arm in competitors:
            query=grid=violations=strict=0
            for i,case in enumerate(d['rows']):
                def get(tag):return case['models'][case['arms'].get(tag,case['arms']['start'])]
                u,v=get('learn'+str(gen)),get(arm)
                violations+=u['bad']+u['gridbad']
                def loss(k):return int((np.array(u[k])>v[k]).any(1).sum())
                query+=loss('errors')
                if u['griderrors'] is not None:grid+=loss('griderrors')
                if i==int(key):strict=int(improves(u['table'],v['table'])[1].sum())
            results[arm]=dict(query=query,grid=grid,violations=violations,strict=strict,
                              ok=bool(query==grid==violations==0 and strict==4))
        stats.append(dict(comparisons=results,passed=all(a['ok']for a in results.values())))
    return dict(stats=stats,consecutive=any(a['passed']and b['passed']for a,b in zip(stats,stats[1:])),
                source=sha(SAVE/(label+'.json')))
if __name__=='__main__':
    decisions={a:test(a,b)for a,b in [('eval','lock'),('replay','expand')]}
    write(SAVE/'decision.json',decisions)
    print([(k,v['consecutive'])for k,v in decisions.items()])
