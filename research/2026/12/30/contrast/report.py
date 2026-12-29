from contrast import *
def summarize(rows):
    def line(a,b):
        win=bad=alarm=changed=0;loss=np.zeros(5,int);suffer=glo=better=0
        for j,row in enumerate(rows):
            arms=row['arms']
            u,v=[row['models'][arms.get(k,arms['start'])] for k in (a,b)]
            bad+=u['bad']+u['gridbad'];alarm+=u['alarms']
            win+=int(improves(u['table'],v['table'])[1].sum())
            d=np.array(u['errors'])-v['errors']
            loss+=(d>0).sum(0);suffer+=(d>0).any(1).sum()
            better+=((d<0).any(1)&(d<=0).all(1)).sum()
            changed+=sum((d!=0).any(1))
            if u['griderrors'] is not None:glo+=(np.array(u['griderrors'])>v['griderrors']).any(1).sum()
        print(f"|{a}|{b}|{bad}|{alarm}|{glo}|{changed}|{better}|{suffer}|{'/'.join(map(str,loss))}|{win}/96|")
    print('# 固定回放\n\n限幅合计两套回放，告警为 7200 点速度增长。五项按位置、速度、力、末速方向、比动能比较。另 22 包原样重放，8 个可变格与全表胜出分子相同。\n')
    print('|臂|对照|限幅|告警|探测退步|查询误差变化|纯获益|查询受损|分项退步|严胜|\n|---|---|---:|---:|---:|---:|---:|---:|---|---|')
    line('start','start')
    for tag in ('raw','delta'):
        for g in (1,2,3):
            a=tag+'learn'+str(g)
            line(a,'start')
            if g>1:
                for b in ('learn'+str(g-1),'cut'+str(g),'reset'+str(g)):line(a,tag+b)
    for g in ('1','2','3'):line('deltalearn'+g,'rawlearn'+g)

def pulse(a):
    print('\n## 未见输入的成对响应\n\n每包 24 点。共同窗口取参考、起点、两种方法三代所有正负支的交集。方向错误按有效步计，幅值、峰时差和比功差先逐对计算后平均。\n')
    print('|包|部署|有效对/已施加|方向错误|加速度差 RMSE|速度差 RMSE|峰时差 ms|比功误差|限幅|\n|---|---|---|---|---:|---:|---:|---:|---:|')
    for j,row in a.items():
        for k,v in row['clips'].items():
            values=[r['errors'][k]for r in row['records']if r['n']>=2]
            fmt=lambda name:f"{np.mean([u[name]for u in values if u[name] is not None]):.5f}"
            ratio=str(sum(u['wrong']for u in values))+'/'+str(sum(u['total']for u in values))
            print('|'+ '|'.join(map(str,[j,k,f"{len(values)}/{len(row['eligible'])}",ratio,*map(fmt,['rmse','vel','lag','work']),sum(v)]))+'|')
if __name__=='__main__':
    r=read(ROOTDIR/'results/eval.json')
    assert sha(ROOTDIR/'results/lock.json')==r['lock']
    summarize(r['rows']);pulse(r['pulse'])
