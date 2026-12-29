from recall import *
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
    for tag in ('instant','memory'):
        for g in (1,2,3):
            a=tag+'learn'+str(g)
            line(a,'start')
            if g>1:
                for b in ('learn'+str(g-1),'cut'+str(g),'reset'+str(g)):line(a,tag+b)
    line('memorylearn3','instantlearn3')
def held(r):
    print('\n## 未见工况\n\n差值误差为匹配步对两种历史之差的平均绝对误差。冲量误差为自然闭环绝对误差均值。方向错误按终点速度符号计。shadow 是未承诺部署的本代最低成本试算。\n')
    print('|包|臂|力差误差 N|加速度差误差 m/s²|反作用速度绝对均值 m/s|冲量误差 N s|方向错|受损题|\n|---|---|---:|---:|---:|---:|---:|---:|')
    for j,v in r['held'].items():
        row=r['rows'][int(j)]
        get=lambda k:v['records'][row['arms'][k]]
        for k in ['start','instantlearn3','memorylearn3','memoryshadow1','memoryshadow2','memoryshadow3']:
            a=get(k)
            harm=int((np.array(a['errors'])>get('start')['errors']).any(1).sum())
            print(f"|{j}|{k}|{a['maeF']:.4f}|{a['maeA']:.4f}|{np.mean(np.abs(a['feedback'])):.5f}|{np.mean(np.abs(a['impulse_error'])):.4f}|{a['wrong_direction']}|{harm}|")
if __name__=='__main__':
    a=read(ROOTDIR/'results/eval.json')
    assert a['lock']==sha(ROOTDIR/'results/lock.json')
    summarize(a['rows']);held(a)
