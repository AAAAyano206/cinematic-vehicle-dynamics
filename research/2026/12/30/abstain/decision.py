from observe import *
def evaluate_file(name):
    d=read(B/name)
    expected='lock.json' if name=='eval.json' else 'repeat.json'
    assert d['lock']==sha(B/expected)
    verdict={}
    for condition,rows in d['rows'].items():
        comparisons=[]
        for gen in (1,2,3):
            group={}
            for tag in ['prior' if gen==1 else 'learn'+str(gen-1)]+[a+str(gen) for a in ('cut','reset','local')]:
                q=grid=bad=strict=0
                for i,r in enumerate(rows):
                    def get(k):return r['models'][r['arms'].get(k,r['arms']['start'])]
                    a,b=get('learn'+str(gen)),get(tag)
                    def harms(field):return int((np.array(a[field])>b[field]).any(1).sum())
                    q+=harms('errors')
                    bad+=a['bad']+a['gridbad']
                    if a['griderrors'] is not None:grid+=harms('griderrors')
                    if i==int(key):strict=int(improves(a['table'],b['table'])[1].sum())
                group[tag]=dict(query=q,probe=grid,exceeded=bad,strict=strict,ok=q==grid==bad==0 and strict==4)
            comparisons.append(group)
        success=[all(t['ok']for t in g.values())for g in comparisons]
        verdict[condition]=dict(groups=comparisons,passed=success,consecutive=success[1] and (success[0] or success[2]))
    return dict(sha=sha(B/name),conditions=verdict)
if __name__=='__main__':
    verdicts={name:evaluate_file(name)for name in ('eval.json','recheck.json')}
    write(B/'decision.json',verdicts)
    print([[v['passed'] for v in d['conditions'].values()]for d in verdicts.values()])
