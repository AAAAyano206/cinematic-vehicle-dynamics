from flight import *
r=read(F/'results/replay.json')
assert r['lock']==sha(F/'results/lock.json')
print('# 成对脉冲共同离面窗口\n\n每行按有效配对取算术均值，方向为非零参考加速度响应上的错步数，时差为两种加速度响应绝对峰值时刻的绝对差。\n')
print('|包|臂|有效对|平均步长数|速度响应 RMSE m/s|加速度响应 RMSE m/s²|方向错误|峰时差 ms|比功差 J/kg|\n|---|---|---:|---:|---:|---:|---:|---:|---:|')
for j,items in r['pulse'].items():
    for arm in ['start','full','static','plain']:
        v=[t[arm]for t in items if arm in t]
        def mean(k):return '—' if not any(a[k]!=None for a in v)else f"{np.mean([a[k]for a in v if a[k]!=None]):.5f}"
        sign=str(sum(a['wrong']for a in v))+'/'+str(sum(a['count']for a in v))
        print('|'+ '|'.join(map(str,[j,arm,len(v),np.mean([t['steps']for t in items if arm in t]),mean('velocity'),mean('acc'),sign,mean('lag_ms'),mean('work')]))+'|')
