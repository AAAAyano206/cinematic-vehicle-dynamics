from tangent import *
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
    for tag in ('center','axes'):
        for g in (1,2,3):
            a=tag+'learn'+str(g)
            line(a,'start')
            if g>1:
                for b in ('learn'+str(g-1),'cut'+str(g),'reset'+str(g)):line(a,tag+b)
    for g in ('1','2','3'):line('axeslearn'+g,'centerlearn'+g)

def extra(r):
    print('\n## 留出点与轨迹覆盖\n\n局部误差依次为中心净加速度、位置和速度有限差分斜率的平均绝对误差。方向错判按符号比较。闭环事件错判依次为离面转向、第二次接触、末速正向。触发数依次为新输入、固定探测、原查询。\n')
    print('|包|方法|局部误差|局部符号错|闭环事件错|轨迹触发|\n|---|---|---|---|---|---|')
    for k,z in r['held'].items():
        row=r['rows'][int(k)]
        for arm in ('start','centerlearn3','axeslearn3'):
            m=z['models'][row['arms'][arm]]
            h=m['held']
            err=(np.array(h['events'])!=z['reference']).sum(0)
            counts=[sum(np.array(m[c]['first'])>=0)for c in ('held','grid','query')]
            print('|'+ '|'.join([k,arm,' / '.join(f'{v:.5f}' for v in h['mae']),*[' / '.join(map(str,a))for a in (h['wrong'],err,counts)]])+'|')
if __name__=='__main__':
    r=read(ROOTDIR/'results/eval.json')
    assert r['lock']==sha(ROOTDIR/'results/lock.json')
    summarize(r['rows']);extra(r)
