from pathlib import Path
import sys
D=Path('research/2026-12-29-adapt')
sys.path.insert(0,'research/2026-12-29-events/code')
from judge import *
p=read(D/'results/predictions.json')
t=read(D/'results/truth.json')
s=read(D/'results/scores.json')
assert t['lock']==sha(D/'results/predictions.json')
assert s['tables']==assess(p['rows'],t['y'])['tables']
print('时钟 4800 Hz 再接触正例',np.array(s['truth_counts'])[:,::2,4].sum(1))
print('方法 峰值误差mm 事件损失 漏报 误报 限幅 相对第三代被严格胜出格数')
for k,a in s['tables'].items():
 if k.startswith('remove'):continue
 print(k,*np.round(np.mean(np.array(a['stats'])[...,0],(0,1)),7),*[np.array(a[m])[:,::2,4].sum() for m in ('fn','fp')],sum(a['clipped']),improves(s['tables']['third'],a)[1].sum())
for r in p['rows']:
 for g,h in [('first','start'),('second','first'),('third','second')]:
    v=r['log'][g]
    terms=[(key,b)for branch in v['editor']for c in branch for key,b in c['derived'] if abs(b)>1e-10]
    print(r['task'],g,'非零变换项',len(terms),'最高次数',max([len(k)for k,b in terms]+[0]),'轨迹改变',r['models'][g]['hash']!=r['models'][h]['hash'],'边界否决',len(v['corner_rejections']))
for name in ['active','distance','random']:
    allobs=[r['log']['observations'][name] for r in p['rows']]
    print(name, 'coverage', [r['coverage']for r in allobs],sum(r['coverage']for r in allobs))
for r in p['rows']:
    obs=list(r['log']['observations'].values())
    for key in ('ids','times','impulse','response'):
        assert all(x[key][:4]==obs[0][key][:4]for x in obs)
    assert all(len(set(x['ids']))==12 and not any(j%4==3 for j in x['ids'])for x in obs)
    for arm in ['randomthird','distancethird','passivethird']:
        assert r['models'][arm]['bad']==0 or isinstance(r['models'][arm]['bad'],int)
