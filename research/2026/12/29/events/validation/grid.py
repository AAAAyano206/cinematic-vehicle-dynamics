"""Summarize transfer on shared, previously disclosed systems."""
from pathlib import Path
import json
import numpy as np
D=Path(__file__).resolve().parents[1]
print("""# 六系统交叉复测

每个目标组用完全相同的坐标、支持数据和评价真值运行三套已冻结的研究程序。对角线复用已锁记录，其余六项重新求解。三套程序的固定回归、核回归及共同起点都逐值相同。公开题的事后复测只诊断迁移，不增加新盲验次数。

|系统|方法|第三代峰值误差 mm|事件损失|再接触漏报／误报|越界|逐代严格格数|第三代严胜切断|第三代严胜清空|
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
elapsed=0
for j,sys in enumerate(['磁阱与拉索','松弛与阀门','热耗散与压密']):
    for i,name in enumerate(['分段方程','曲线生成','因果记忆']):
        path=f'grid-{i}-{j}.json'
        z=json.loads((D/'results'/path).read_bytes())
        elapsed+=z['elapsed']
        a=z['tables']['third'];summary=z['summary'];b=summary['third']['controls']
        peak,event=np.array(a['stats'])[...,0].mean((0,1))
        fn,fp=[np.array(a[m])[:,::2,4].sum()for m in ('fn','fp')]
        passed='、'.join(str(summary[k]['strict'])for k in ('first','second','third'))
        print(f"|{sys}|[{name}](../results/{path})|{peak:.6f}|{event:.7f}|{fn}／{fp}|{sum(a['clipped'])}|{passed}|{b['cut3']['strict']}|{b['clean3']['strict']}|")
print(f"""
每行 16 格。次数只数 4800 Hz 的 512 条工况。越界表示至少一次触发数值限幅的轨迹数，此行不得作为合格候选。运行合计 {elapsed:.2f} 秒，采用两个短进程并行。第一套从初始式到第三代，后两套另从第一套首代出发，计算量不同。行间比较可以检查跨系统退化，不能把差异单独归因于某个模块。

[交叉执行](../validation/transfer.py) · [制表](../validation/grid.py)。在空白 grid 输出目录中，依次传入方法与系统索引 0、1、2 的九种组合。""")
