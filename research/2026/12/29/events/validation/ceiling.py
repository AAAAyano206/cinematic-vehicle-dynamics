"""Post-hoc, label-aware feasibility bound on the fixed proposal archive only."""
import sys,tempfile,importlib,json
from pathlib import Path
base=Path(__file__).resolve().parents[1]
idx=int(sys.argv[1])
D=[base,base/'extension',base/'latent'][idx]
sys.path[:0]=[str(D),str(base/'code')]
from common import *
if idx==2:from runtime import build,load,rollout
from metric import readout,decode
from judge import measures,improves
d=D/'results'
truth=decode(read(d/'truth.json')['y'])
tables=read(d/'scores.json')['tables']
p=read(d/'predictions.json')
def table(k,j):
    return {x:np.array(v)[j]for x,v in tables[k].items()}
def adapt(t):return t if type(t)==int else (t[0],adapt(t[1]),adapt(t[2]),t[3])

def audit():
    seeds=[s for a in p['seeds']for s in np.random.SeedSequence(a).spawn(2)]
    result=[]
    for j,(row,seed) in enumerate(zip(p['rows'],seeds)):
        q=inputs(seed)[2]
        hist=row['log'];memo={};parent=[(table('start',j),np.ones(4,dtype=bool))]
        levels=[]
        for g,name in enumerate(['first','second','third']):
            record=hist[name]
            programs=[record['guarded']]+[z['program']for z in record['candidates'if not idx else 'trials']]
            if g:
                # Superset includes ALL recombinations of the best proposal and its actual parent.
                ancestor=hist[['first','second'][g-1]]['guarded']
                programs.extend([[record['raw'][i]if mask&(1<<i)else ancestor[i]
                                  for i in range(4)]for mask in range(1,16)])
            arms=[];stats=[];used=set()
            for pg in programs:
                key=digest(pg)
                if key in used:continue
                used.add(key)
                if key not in memo:
                    for r in pg:r['terms']=list(map(adapt,r['terms']))
                    traj,bad,_=rollout(pg,q)
                    y=readout(traj,4800).reshape(2,64,7).repeat(2,0)
                    stats0=measures(y,truth[j])[0]
                    memo[key]=(stats0,bad)
                a,bad=memo[key]
                if not stats:
                    ensure(a['stats']==table(name,j)['stats'].tolist(),'deployed control')
                possible=np.logical_or.reduce([improves(a,b)[1]&reach for b,reach in parent])
                controls=np.ones(4,dtype=bool)
                if g:
                    suf='3'if g==2 else ''
                    for other in ['fixed','kernel',*[k+suf for k in ('cut','clean','restart','frozen')]]:
                        controls&=improves(a,table(other,j))[0]
                stats.append(dict(program=key,clipped=bad,path=possible.tolist(),wins=controls.tolist()))
                arms.append((a,possible))
            levels.append(stats)
            parent=arms
        result.append(levels)
    write(d/'ceiling.json',result)
    for g in range(3):
        feas=[sum(np.any([[a['path'],a['wins'],np.logical_and(a['path'],a['wins'])][k]for a in r[g]],axis=0).sum() for r in result)for k in range(3)]
        print(idx,g+1,sum(len(r[g])for r in result),feas)
with tempfile.TemporaryDirectory()as tmp:
    path=Path(tmp)/'ceiling.so'
    build(path);load(path);audit()
