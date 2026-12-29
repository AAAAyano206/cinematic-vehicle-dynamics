from score import *
res=read(EXP_DIR/'results/test.json')
assert res['lock']==sha(EXP_DIR/'results/frozen.json')
assert len(res['rows'])==24
def line(group,a,b):
    win=hit=wrong=miss=alarm=changes=0
    regress=np.zeros(5,int)
    for j in group:
        grid=res['rows'][j]['grid']
        q=res['rows'][j]['query']
        t=grid['records'][grid['keys'][a]]
        hit+=len(t['right']);wrong+=len(t['wrong']);miss+=len(t['missed']);alarm+=t['alarms']
        x,y=[q['records'][q['keys'][k]] for k in (a,b)]
        win+=int(improves(x['table'],y['table'])[1].sum())
        diff=np.zeros(128,int)
        diff[x['used']]+=1
        diff[y['used']]-=1
        changes+=sum(diff!=0)
        regress+=(np.array(q['deltas'])*diff[:,None]>0).sum(0)
    print(f"|{a}|{b}|{hit}/{wrong}/{miss}|{alarm}|{changes}|{win}/{4*len(group)}|{' / '.join(map(str,regress))}|")
print('# 两个方向分别审查\n\n探测列依次为纯获益、误收、漏收，按位置、速度、力三项判定。增长告警为部署绝对数。查询退步逐题比较位置、速度、力、末速方向、比动能。')
for group,title in [(range(24),'全部 24 包'),([12],'psi 学习，rho 留出'),([21],'rho 学习，psi 留出')]:
    print('\n## '+title+'\n\n|部署|对照|探测|告警|查询变化|严胜|查询退步|\n|---|---|---|---:|---:|---:|---|')
    for name in ('start','all','alarm','learn1','learn2','learn3','cut2','cut3','reset3'):line(group,name,'start')
    for g in [2,3]:
        for k in ['learn'+str(g-1),'cut'+str(g),'reset'+str(g)]:line(group,'learn'+str(g),k)
