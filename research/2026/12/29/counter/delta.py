"""Compare all actual deployments, including regressions against intermediate parents."""
from archive import *
rows=read(D/'results/local.json')['rows']
assert len(rows)==24
print('# 局部改写的逐题差分\n\n四项依次为位置、速度、末速符号错误、平动比动能的误差。每项按 3072 题逐题计，不合并均值。\n')
for challenger,base in [('learn1','start'),('learn2','learn1'),('learn3','learn2'),('learn3','start'),('learn3','cut3'),('learn3','reset3')]:
    def errors(k):
        return np.vstack([r['assessed'][r['models'][k]]['errors']for r in rows])[:,[0,1,3,4]]
    change=errors(challenger)-errors(base)
    assert np.isfinite(change).all()
    print('-',challenger,'相对',base,'改善',(change<0).sum(0).tolist(),'退步',(change>0).sum(0).tolist(),'变化题数',np.any(change!=0,1).sum())
print('\n## 第一批 psi 索引 100\n\n|臂|位置 m|速度 m/s|峰速 m/s|末速方向误判|平动比动能 J/kg|\n|---|---:|---:|---:|---:|---:|')
r=rows[21]
for k in ['start','learn1','learn2','learn3','cut3','reset3','uniform3']:
    print('|'+k+'|'+'|'.join(f'{v:.6f}' for v in r['assessed'][r['models'][k]]['errors'][100])+'|')
