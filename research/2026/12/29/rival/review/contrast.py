"""Separate gains in physical observation from gains in model behaviour."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D.parent/'2026-12-29-events/code'))
from judge import *
p=read(D/'results/predictions.json');s=read(D/'results/scores.json')
T=s['tables']
print('# 对照拆分\n')
print('|支持任务|学习有效次数|纯距离|随机|学习末代事件误差|纯距离|随机|被动|')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for j,r in enumerate(p['rows']):
    n=[str(r['log']['observations'][k]['coverage'])for k in ['active','distance','random']]
    e=[f"{np.array(T[k]['stats'])[j,:,1,0].mean():.7f}" for k in ['third','distancethird','randomthird','passivethird']]
    print('|'+ '|'.join([str(j//2+1)+' '+r['task'],*n,*e])+'|')
print('\n每包探测 12 次，每包事件误差取四格均值。\n')
print('|末代相对对照|双均值改善格数|严格胜出|严格落败|完全相同的轨迹包数|')
print('|---|---:|---:|---:|---:|')
for k in ['disagreethird','amplitudethird','distancethird','randomthird','passivethird','cut3','frozen3','restart3','clean3','fixed','kernel']:
    a,b=improves(T['third'],T[k]);c=improves(T[k],T['third'])[1]
    same=sum(r['models']['third']['hash']==r['models'][k]['hash']for r in p['rows'])
    print(f'|{k}|{a.sum()}|{b.sum()}|{c.sum()}|{same}/4|')
