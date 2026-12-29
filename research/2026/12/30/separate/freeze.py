import sys
from pathlib import Path
EXP_DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(EXP_DIR.parent/'2026-12-30-onset'))
from learn import *
import policy

def models(j,row,train):
    old=read(D/'results/local.json')['rows'][j]
    x=np.unique(np.vstack([l['probe']for l in old['logs'].values()]),axis=0)
    assert len(x)==300
    p=restore_parent(old,row,train[3::4])
    both=[]
    for name in ['adaptive','onset']:
        r=read(HERE/f'results/{name}.json')['rows'][j]
        m=copy.deepcopy(p)
        for g in (1,2,3):
            l=r['logs'][f'learn{g}']
            if l['selected'] is not None:
                t=l['trials'][l['selected']]
                b=m[int(l.get('observations',[l])[-1]['event'][2])]
                b['terms'].append(restore(t['term']));b['weights'].append(t['weight'])
            assert digest(m)==l['winner']
        both.append(m)
    return x,both

def run():
    archive=read(HERE/'results/physical.json')['rows']
    output={}
    for j in (12,21):
        campaign=campaigns[j//4]
        p=read(campaign/'results/predictions.json')
        row=p['rows'][j%4]
        seed=[s for n in p['seeds']for s in np.random.SeedSequence(n).spawn(2)][j%4]
        x,pool,_=inputs(seed)
        grid,m=models(j,row,np.vstack([x,pool[:24]]))
        pair=[test(t,grid)[0] for t in m]
        d=policy.features(grid,*pair)
        labels=next(a for a in archive if a['package']==j)['measured']
        errors=[np.array(labels[k]['errors'])for k in ('adaptive','onset')]
        output[str(j)]=policy.fit(d,errors)
    return output

if __name__=='__main__':
    t=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        setup(Path(tmp))
        output=run()
        write(EXP_DIR/'results/frozen.json',dict(seconds=time.monotonic()-t,code=sha(EXP_DIR/'policy.py'),sources=output))
