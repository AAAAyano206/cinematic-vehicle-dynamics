from archive import *
def report(name):
    rows=read(D/'results'/(name+'.json'))['rows']
    assert len(rows)==24
    print('# '+name+' 逐臂核查\n\n比较共同起点。每行 96 格、3072 题。退步依次是位置、速度、方向、平动比动能，按题计。候选按实际尝试计，包含重复。\n')
    print('|臂|尝试|采用|部署变化包数|严格胜格|限幅题|新增退步|失稳题速度峰值 m/s|\n|---|---:|---:|---:|---:|---:|---|---:|')
    for k in rows[0]['models']:
        count=accepted=diff=wins=bad=0
        loss=np.zeros(4,int)
        for j,r in enumerate(rows):
            log=r['logs'].get(k,{})
            count+=len(log.get('trials',[]))
            accepted+=log.get('selected') is not None
            a,b=[r['assessed'][r['models'][t]] for t in (k,'start')]
            diff+=a['hash']!=b['hash']
            wins+=improves(a['table'],b['table'])[1].sum()
            bad+=a['bad']
            loss+=(np.array(a['errors'])>np.array(b['errors'])).sum(0)[[0,1,3,4]]
            if j==21:peak=a['errors'][100][2]
        print(f"|{k}|{count}|{accepted}|{diff}|{wins}|{bad}|{' / '.join(map(str,loss))}|{peak:.4f}|")
    for g in (2,3):
        for k in ('cut','reset','learn'):
            pairs=[(r['assessed'][r['models'][t]] for t in ('learn'+str(g),k+str(g-(k=='learn')))) for r in rows]
            print('\n第',g,'代相对',k,'对照或上代严胜',sum(improves(a['table'],b['table'])[1].sum() for a,b in pairs),'/ 96。')
if __name__=='__main__':report(sys.argv[1])
