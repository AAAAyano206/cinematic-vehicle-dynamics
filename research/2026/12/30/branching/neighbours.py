"""Attribute the two published sign failures, without a new search."""
from evaluate import *
def explain():
    log=read(FOLDER/'results/lock.json')['logs']['12']
    record=read(FOLDER/'results/scores.json')['rows'][12]['query']
    row,x,q,trace,_=next(c for j,c in enumerate(cases()) if j==12)
    grid,pair=models(12,row,x)
    z,_,_=inputs_for(pair,grid);u,can,same=inputs_for(pair,q)
    a=(z-log['mean'])/log['scale'];b=(u-log['mean'])/log['scale']
    print('# 两条已知方向错误的新距离解释\n\n按旧特征、事件特征、交互项拆分平方距离。匹配要求两响应的接触次数、离面次数及末速符号均与邻居相同。\n')
    print('|查询|预算|最近探测|平方距离分项|预测事件匹配|邻居标正|两轨末速同号|采纳|保护后采纳|\n|---|---|---|---|---|---|---|---|---|')
    for idx in (64,116):
        for g,r in enumerate(log['active'],1):
            s=r['step'];code=s['options'][s['picked']]['code']
            dist=(metricfit.vector(a[r['seen']],code)-metricfit.vector(b[[idx]],code))**2
            k=int(dist.sum(1).argmin());j=r['seen'][k]
            groups=[dist[k,:45].sum(),dist[k,45:87].sum(),dist[k,87]]
            match=np.array_equal(z[j,[45,46,52,59,60,66]],u[idx,[45,46,52,59,60,66]])
            apply=bool(can[idx] and r['labels'][k])
            for suffix,want in [('',apply),('sign',apply and same[idx])]:
                arm='activelearn'+suffix+str(g)
                assert (idx in record['records'][record['names'][arm]]['used'])==want
            print('|',idx,'|',4*g,'|',j,'|',' / '.join(f'{t:.4f}' for t in groups),'|',match,'|',r['labels'][k],'|',same[idx],'|',apply,'|',apply and same[idx],'|')
if __name__=='__main__':
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp));explain()
