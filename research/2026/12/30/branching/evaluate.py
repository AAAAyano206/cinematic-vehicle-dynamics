from study import *

def decisions(log,pair,grid,x):
    base,_,_=inputs_for(pair,grid)
    z,allowed,same=inputs_for(pair,x)
    center=log['mean'];std=log['scale']
    base=(base-center)/std;z=(z-center)/std
    masks=dict(start=np.zeros(len(x),bool),all=allowed,sign=allowed&same)
    for path in ['active','random']:
        for g,entry in enumerate(log[path],1):
            s=entry['step'];c=entry['clean']
            def classify(code):
                targets=metricfit.vector(z,code)
                anchors=metricfit.vector(base[entry['seen']],code)
                return allowed&np.array(entry['labels'],bool)[nearest(targets,anchors)]
            for arm,code in [('old',None),('learn',s['options'][s['picked']]['code']),
                             ('cut',s['options'][s['cut']]['code']),('reset',c['options'][c['picked']]['code'])]:
                m=classify(code)
                masks[path+arm+str(g)]=m
                if arm in ('old','learn'):masks[path+arm+'sign'+str(g)]=m&same
    return masks

def evaluate(data):
    src=read(EXP_DIR/'results/test.json')['rows']
    out=[]
    for j,(row,train,q,trace,y)in enumerate(cases()):
        grid,pair=models(j,row,train)
        log=data[str(j)] if j in (12,21) else None
        record={}
        for key,x in [('grid',grid),('query',q)]:
            parent=src[j][key]
            assert digest(x.tolist())==parent['coordinates']
            runs=[test(p,x)for p in pair]
            assert all(t[2]==0 for t in runs)
            a,b=[t[0]for t in runs]
            if not log:
                assert checksum(a)==checksum(b)
                if key=='query':assert checksum(a)==parent['records'][parent['keys']['start']]['hash']
                record[key]=dict(hash=checksum(a),n=len(x),alarm=int(sum(runs[0][1]>8)))
                continue
            masks=decisions(log,pair,grid,x)
            d=np.array(parent['deltas'])
            good=(d<=0).all(1)&(d<0).any(1)
            harm=(d>0).any(1)
            seen=np.zeros(len(d),bool)
            if key=='grid':seen[log['exclude']]=True
            names={};records={}
            for arm,m in masks.items():
                used=np.flatnonzero(m).tolist()
                h=digest(used);names[arm]=h
                if h in records:continue
                z={k:np.where(m[:,None],b[k],a[k])for k in a}
                r=dict(used=used,hit=int(sum(m&~seen&good)),wrong=int(sum(m&~seen&harm)),
                       missed=int(sum(~m&~seen&good)),alarm=int(sum(np.where(m,runs[1][1],runs[0][1])>8)),
                       hash=checksum(z))
                if key=='query':
                    r['table']=measures(readout(z,4800).reshape(2,64,7).repeat(2,0),y)[0]
                    if arm in ('start','all'):assert r['hash']==parent['records'][parent['keys'][arm]]['hash']
                records[h]=r
            record[key]=dict(names=names,records=records,n=len(x),excluded=int(sum(seen)))
        out.append(record)
    return out

if __name__=='__main__':
    start=time.monotonic()
    lock=FOLDER/'results/lock.json'
    frozen=read(lock)
    assert frozen['code']==[sha(FOLDER/n)for n in ('metricfit.py','study.py')]
    assert frozen['data']==sha(EXP_DIR/'results/test.json')
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        output=evaluate(frozen['logs'])
        write(FOLDER/'results/scores.json',dict(lock=sha(lock),rows=output,seconds=time.monotonic()-start))
