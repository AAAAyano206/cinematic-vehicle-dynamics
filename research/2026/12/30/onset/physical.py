"""Post-selection true dynamics on previously unlabelled development probes."""
from learn import *

def check():
    sources=[read(HERE/f'results/{n}.json')['rows']for n in ('onset','adaptive')]
    local=read(D/'results/local.json')['rows']
    output=[]
    for j,(row,xtrain,q,trace,y) in enumerate(cases()):
        if all(len(set(r[j]['models'].values()))==1 and not r[j]['logs']['learn1']['trials'] for r in sources):continue
        old=local[j]
        x=np.unique(np.vstack([l['probe']for l in old['logs'].values()]),axis=0)
        p=restore_parent(old,row,xtrain[3::4])
        truth=trace(row['task'],x,4800)
        model={'start':p}
        for name,rows in zip(('onset','adaptive'),sources):
            deployed=copy.deepcopy(p)
            for g in [1,2,3]:
                l=rows[j]['logs'][f'learn{g}']
                if l['selected'] is not None:
                    sel=l['trials'][l['selected']]
                    event=l.get('observations',[l])[-1]['event']
                    b=deployed[int(event[2])]
                    b['terms'].append(restore(sel['term']));b['weights'].append(sel['weight'])
                assert digest(deployed)==l['winner']
            model[name]=deployed
        def evaluate(m):
            a,clips,_=rollout(m,x)
            err=np.stack([np.sqrt(((a[k]-truth[k])**2).mean(1))for k in ('q','v','f')],1)
            return dict(clips=clips,errors=err.tolist(),peak=[float(abs(a[k]).max())for k in ('q','v','f')])
        res={n:evaluate(m)for n,m in model.items()}
        for name,d in res.items():
            delta=np.array(d['errors'])-np.array(res['start']['errors'])
            print(j,name,'better',(delta<0).sum(0),'worse',(delta>0).sum(0),'max',np.round(d['peak'],3))
        output.append(dict(package=j,measured=res,truth_peak=[float(abs(truth[k]).max())for k in ('q','v','f')]))
    return output

if __name__=='__main__':
    t=time.monotonic()
    with tempfile.TemporaryDirectory()as tmp:
        setup(Path(tmp))
        write(HERE/'results/physical.json',dict(rows=check(),seconds=time.monotonic()-t))
