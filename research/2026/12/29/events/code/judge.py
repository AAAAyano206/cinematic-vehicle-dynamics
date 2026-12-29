from common import *
from metric import decode,loss
from intervals import paired

def measures(p,y):
    diff=loss(p,y)
    peak=diff[...,0];event=diff[...,1:].mean(-1)
    def stats(e):
        return np.stack([e.mean(-1),np.quantile(e,.95,axis=-1),e.max(-1)],axis=-1)
    fp=np.isfinite(p[...,:6])&np.isnan(y[...,:6])
    fn=np.isnan(p[...,:6])&np.isfinite(y[...,:6])
    stats_all=np.stack([stats(peak),stats(event)],axis=-2)
    matched=np.isfinite(p[...,:6])&np.isfinite(y[...,:6])
    mae=np.nansum(abs(p[...,:6]-y[...,:6]),axis=-2)/np.maximum(1,matched.sum(-2))
    values=dict(stats=stats_all,fields=diff.mean(-2),fn=fn.sum(-2),fp=fp.sum(-2),
             matched=matched.sum(-2),mae=mae,negatives=(p[...,0]<0).sum(-1),
             censored=p[...,6].sum(-1),truncerr=(p[...,6]!=y[...,6]).sum(-1))
    return {k:z.tolist()for k,z in values.items()},np.stack([peak,event])

def improves(a,b):
    A,B=[np.array(x['stats'])for x in (a,b)]
    good=((A[...,0]<=.98*B[...,0])&(A[...,0]<B[...,0])).all(-1)
    strict=good&(A[...,1:]<=B[...,1:]).all((-1,-2))
    for k in ('fields','fn','fp'):
        strict&=(np.array(a[k])<=np.array(b[k])).all(-1)
    strict&=np.asarray(a['negatives'])<=np.asarray(b['negatives'])
    strict&=np.asarray(a['truncerr'])<=np.asarray(b['truncerr'])
    return good,strict

def assess(rows,truth,interval=False):
    y=decode(truth)
    tables={};errors={}
    for arm in rows[0]['models']:
        raw=decode([row['models'][arm]['obs']for row in rows])
        p=raw.reshape(len(rows),2,64,7).repeat(2,axis=1)
        tables[arm],errors[arm]=measures(p,y)
        tables[arm]['clipped']=[row['models'][arm]['bad']for row in rows]
    summary={}
    for name,parent in [('first','start'),('second','first'),('third','second')]:
        good,strict=improves(tables[name],tables[parent])
        summary[name]=dict(gain=int(good.sum()),strict=int(strict.sum()))
    for final in ('second','third'):
        tests=['fixed','kernel','cut','frozen','restart','clean'] if final=='second'else ['fixed','kernel','cut3','frozen3','restart3','clean3']
        good=improves(tables['first'],tables['start'])[1]&improves(tables['second'],tables['first'])[1]
        if final=='third':good&=improves(tables['third'],tables['second'])[1]
        controls={}
        for c in [*tests,('raw' if final=='second'else 'raw3')]:
            gain,strict=improves(tables[final],tables[c])
            delta=errors[c]-errors[final]
            record=dict(gain=int(gain.sum()),strict=int(strict.sum()),
                       worse=(delta.mean(-1)<0).sum((1,2)).tolist(),
                       same=(delta.mean(-1)==0).sum((1,2)).tolist())
            if c in tests:
                good&=gain
                if interval:
                    record['ci']=[paired(e.reshape(2,2,4,64),81351)for e in delta]
            controls[c]=record
        summary[final].update(controls=controls,eligible=int(good.sum()),
             bounds=bool(interval and all(np.all(np.array(controls[k]['ci'])[:,:,0]>0)for k in tests)),
             stable=not any(sum(tables[k]['clipped'])for k in
                  (('start','first','second')if final=='second'else ('start','first','second','third'))))
    return dict(summary=summary,tables=tables,
        truth_counts=np.isfinite(y[...,:6]).sum(-2).tolist(),truncated=y[...,6].sum(-1).tolist())
