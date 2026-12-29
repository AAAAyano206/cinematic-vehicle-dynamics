from evaluate import *
src=read(EXP_DIR/'results/test.json')['rows']
def report(name='scores'):
    payload=read(FOLDER/f'results/{name}.json')
    rows=payload['rows']
    assert len(rows)==24
    def line(a,b='start'):
        numbers=np.zeros(5,int);loss=np.zeros(5,int);changes=wins=0
        for j,r in enumerate(rows):
            if j not in (12,21):
                numbers[3]+=r['grid']['alarm']
                continue
            get=lambda key,arm:r[key]['records'][r[key]['names'][arm]]
            u=get('grid',a)
            x,y=get('query',a),get('query',b)
            numbers+=[u['hit'],u['wrong'],u['missed'],u['alarm'],x['wrong']]
            mask=np.zeros(128,int)
            mask[x['used']]+=1;mask[y['used']]-=1
            changes+=sum(mask!=0)
            loss+=(np.array(src[j]['query']['deltas'])*mask[:,None]>0).sum(0)
            wins+=int(improves(x['table'],y['table'])[1].sum())
        print(f"|{a}|{b}|{'/'.join(map(str,numbers[:3]))}|{numbers[3]}|{changes}|{numbers[4]}|{'/'.join(map(str,loss))}|{wins}/8|")
    print('# 整轨对照\n\n共同未见探测列为相对起点的捕获、误收、漏收。告警为全部 7200 点。查询受损题数相对起点，变化及分项退步相对指定对照。退步依次为位置、速度、力、方向与比动能。有效 8 格以外的 88 格两轨相同，全部 96 格胜出分子不变。\n')
    print('|部署|对照|未见探测|告警|查询变化|查询受损|各项退步|严胜|\n|---|---|---|---:|---:|---:|---|---|')
    for arm in ['start','all','sign']:line(arm)
    for path in ('active','random'):
        for g in (1,2,3):
            for arm in ('old','oldsign','learn','learnsign','cut','reset'):line(path+arm+str(g))
            if g>1:
                for b in ('learn'+str(g-1),'cut'+str(g),'reset'+str(g)):line(path+'learn'+str(g),path+b)
if __name__=='__main__':report()
