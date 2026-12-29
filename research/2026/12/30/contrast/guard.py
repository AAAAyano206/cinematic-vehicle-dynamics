"""Post-selection audit. No hidden queries used for this counterfactual."""
from contrast import *
print('# 开发期逐题护栏事后检查\n')
print('只检查第一代，若部署改变，不能将旧候选表当作新亲代的后续提案。\n')
print('|锁|包|臂|有损失下降且不限幅|同时无逐题退步|最低受损题数|\n|---|---|---|---:|---:|---:|')
for file,arms in [('lock',['raw','delta']),('refit',['delta'])]:
    lock=read(ROOTDIR/f'results/{file}.json')
    for key,r in lock['rows'].items():
        for arm in arms:
            entry=r['runs'][arm][0]['main']
            candidates=[t for t in entry['trials'] if not t['clips'] and t['loss']<entry['prior']]
            print('|'+ '|'.join(map(str,[file,key,arm,len(candidates),sum(t['harm']==0 for t in candidates),
                 min((t['harm'] for t in candidates),default='—')]))+'|')
