from flight import *
def unpack(raw):
    p=copy.deepcopy(raw)
    for b in p:b['terms']=list(map(restore,b['terms']))
    assert digest(p)==digest(raw)
    return p

def evaluate(lock):
    out=[]
    previous=read(EXP_DIR/'results/test.json')['rows']
    for j,(row,train0,q,trace,y)in enumerate(cases()):
        grid,pair=models(j,row,train0);base=pair[0]
        old=previous[j]['query']
        ref=trace(row['task'],q,HZ)
        alts={'start':digest(base)}
        programs={digest(base):base}
        if str(j) in lock:
            r=lock[str(j)]
            assert r['base']==digest(base)
            alts.update(r['deployed'])
            programs.update({k:unpack(m) for k,m in r['programs'].items()})
        gridref=trace(row['task'],grid,HZ)if len(alts)>1 else None
        records={}
        for key in dict.fromkeys(alts.values()):
            m=programs[key]
            a,bad,_=rollout(m,q)
            h=checksum(a)
            if key==alts['start']:assert h==old['records'][old['keys']['start']]['hash']
            z,rate,clips=test(m,grid)
            table=measures(readout(a,HZ).reshape(2,64,7).repeat(2,0),y)[0]
            records[key]=dict(hash=h,table=table,errors=scores(a,ref).tolist(),bad=bad,gridbad=clips,
                     gridhash=checksum(z),alarms=int(sum(rate>8)),peak=float(max(rate)),v1=a['v'][:,1].tolist(),
                     griderrors=None if gridref is None else scores(z,gridref).tolist())
        out.append(dict(task=row['task'],arms=alts,models=records))
    return out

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
    for tag in ('full','plain','static'):
        for g in (1,2,3):
            a=tag+'learn'+str(g)
            line(a,'start')
            if g>1:
                for b in ('learn'+str(g-1),'cut'+str(g),'reset'+str(g)):line(a,tag+b)
    for b in ('plainlearn3','staticlearn3'):line('fulllearn3',b)
if __name__=='__main__':
    start=time.monotonic()
    p=F/'results/lock.json'
    lock=read(p)
    assert lock['code']==sha(F/'flight.py')
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        rows=evaluate(lock['rows'])
        write(F/'results/check.json',dict(rows=rows,seconds=time.monotonic()-start,lock=sha(p)))
        summarize(rows)
