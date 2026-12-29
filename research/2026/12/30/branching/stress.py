from evaluate import *

def batch(j,pair,grid,q,y,src):
    x,pool,_=inputs_for(pair,grid)
    allowed=np.flatnonzero(pool)
    u,can,same=inputs_for(pair,q)
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-9)
    x=(x-mu)/sd;u=(u-mu)/sd
    a,b=[test(p,q)[0] for p in pair]
    labels=np.array(src['grid']['deltas'])
    query=src['query'];delta=np.array(query['deltas'])
    baseline=query['records'][query['keys']['start']]['table']
    cache={};paths=[]
    for seed in range(8200,8232):
        path=np.random.default_rng([seed,j]).permutation(allowed)[:12]
        hist=np.zeros(6);parent=None;generations=[]
        for n in (4,8,12):
            seen=path[:n]
            v=labels[seen]
            target=(v<=0).all(1)&(v<0).any(1)
            step,hist=train(x[seen],target,parent,hist)
            clean,_=train(x[seen],target,None,np.zeros(6))
            parent=step['options'][step['picked']]['code']
            cut=step['options'][step['cut']]['code']
            reset=clean['options'][clean['picked']]['code']
            rec=dict(picks=[step['picked'],step['cut'],clean['picked']],candidates=digest(step['options']),arms={})
            for name,code in [('learn',parent),('cut',cut),('reset',reset)]:
                m=can&target[nearest(metricfit.vector(u,code),metricfit.vector(x[seen],code))]
                for suffix,mask in [('',m),('sign',m&same)]:
                    key=digest(np.flatnonzero(mask).tolist())
                    rec['arms'][name+suffix]=key
                    if key in cache:continue
                    z={k:np.where(mask[:,None],b[k],a[k])for k in a}
                    table=measures(readout(z,4800).reshape(2,64,7).repeat(2,0),y)[0]
                    cache[key]=dict(used=np.flatnonzero(mask).tolist(),hash=checksum(z),
                        harmed=int(sum((delta[mask]>0).any(1))),loss=(delta[mask]>0).sum(0).tolist(),
                        wins=int(improves(table,baseline)[1].sum()),table=table)
            generations.append(rec)
        paths.append(dict(seed=seed,selected=path.tolist(),generations=generations))
    return dict(paths=paths,cache=cache)

def run():
    src=read(EXP_DIR/'results/test.json')['rows']
    output=[]
    for j,(row,trainset,q,trace,y) in enumerate(cases()):
        if j not in (12,21):continue
        grid,pair=models(j,row,trainset)
        output.append(batch(j,pair,grid,q,y,src[j]))
    return output

def report(rows):
    print('# 固定八格的随机路径敏感性\n\n每项都是 32 条路径中的次数。退步按五项中任一项，零变化单列。最后两列比较两包的实际查询轨迹，均用相同符号保护。\n')
    print('|代|方法|零退步且有严胜|有退步|零变化|不同于切断|不同于清空|\n|---|---|---:|---:|---:|---:|---:|')
    for g in range(3):
        for name in ('learn','cut','reset','learnsign','cutsign','resetsign'):
            count=np.zeros(5,int)
            suffix='sign' if name.endswith('sign')else ''
            for i in range(32):
                def get(k):return [r['cache'][r['paths'][i]['generations'][g]['arms'][k]]for r in rows]
                def hashes(k):return [x['hash']for x in get(k)]
                v=get(name);bad=any(x['harmed']for x in v)
                count+=[not bad and any(x['wins']for x in v),bad,not any(x['used']for x in v),
                        hashes(name)!=hashes('cut'+suffix),hashes(name)!=hashes('reset'+suffix)]
            print('|'+str(g+1)+'|'+name+'|'+'|'.join(map(str,count))+'|')

if __name__=='__main__':
    t=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        out=run()
        write(FOLDER/'results/stress.json',dict(rows=out,seconds=time.monotonic()-t,code=sha(FOLDER/'metricfit.py')))
        report(out)
