from freeze import *
rows=read(EXP_DIR/'results/active.json')['rows']
print('# 主动观察与随机对照\n\n两个包分别使用相同预算。每档比较该档共同剩余点，不能把不同档的总数直接当作纵向收益。查询为两包共 256 题，位置、速度、力、方向、比动能按题计。\n')
print('|每包预算|臂|剩余|捕获|误收|漏收|查询变化|严胜|查询退步|\n|---|---|---:|---:|---:|---:|---:|---:|---|')
for n in (4,8,12):
    for arm in ['active','random','source','reject']:
        rr=[r for row in rows for r in row['rows']if r['n']==n and r['arm']==arm]
        cells=[sum(t[k]for t in rr)for k in ['remaining','right','wrong','miss']]
        change=sum(len(t['query'])for t in rr)
        wins=sum(t['wins']for t in rr)
        worse=np.sum([t['worse']for t in rr],0)
        print('|'+ '|'.join(map(str,[n,arm,*cells,change,str(wins)+'/8',' / '.join(map(str,worse))]))+'|')
