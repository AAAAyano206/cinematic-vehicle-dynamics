"""Post hoc checks only. No selection or deployment paths use query labels here."""
from evaluate import *
from collections import Counter
from itertools import product

def audit():
    data=read(FOLDER/'results/stress.json')
    assert data['code']==sha(FOLDER/'metricfit.py')
    print('# 配对轨迹与固定响应上界\n')
    for arm in ['learnsign','cutsign','resetsign']:
        patterns=Counter()
        for i in range(32):
            flags=[]
            for g in range(3):
                a=[r['cache'][r['paths'][i]['generations'][g]['arms'][arm]]for r in data['rows']]
                flags.append(str(int(not any(x['harmed'] for x in a)and any(x['wins'] for x in a))))
            patterns[''.join(flags)]+=1
        print('-',arm,dict(sorted(patterns.items())))
    print('\n三位依次为三代。1 代表对共同起点逐题零退步且至少有一格严格获益，未检验对亲代持续改善。\n')
    src=read(EXP_DIR/'results/test.json')['rows']
    for j,(row,train,q,trace,y)in enumerate(cases()):
        if j not in (12,21):continue
        grid,pair=models(j,row,train)
        d=np.array(src[j]['query']['deltas'])
        good=np.flatnonzero((d<=0).all(1)&(d<0).any(1))
        a,b=[readout(test(m,q)[0],4800)for m in pair]
        assert np.array_equal(a[(d==0).all(1)],b[(d==0).all(1)],equal_nan=True)
        baseline=src[j]['query']['records'][src[j]['query']['keys']['start']]['table']
        counts=Counter()
        for bits in product([False,True],repeat=len(good)):
            z=a.copy();idx=good[np.array(bits,dtype=bool)];z[idx]=b[idx]
            judge=measures(z.reshape(2,64,7).repeat(2,0),y)[0]
            counts[int(improves(judge,baseline)[1].sum())]+=1
        print('-',j,'可用题',good.tolist(),'严格胜格数到子集数量',dict(counts))
if __name__=='__main__':
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp));audit()
