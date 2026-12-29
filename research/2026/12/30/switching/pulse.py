from switch import *
import inspect

def kicked():
    src=inspect.getsource(integrate)
    marker='        q[:,k+1]=p+v[:,k+1]/hz'
    assert src.count(marker)==1
    src=src.replace('m,x,hz=HZ','m,x,hz,kick').replace(marker,
            '        v[kick[:,0]==k,k+1]+=kick[kick[:,0]==k,1]\n'+marker)
    ns=dict(np=np,HZ=HZ)
    exec(src,ns)
    return ns['integrate']

def main():
    fast=kicked()
    lock=read(R/'lock.json')['rows']['21']
    data=read(R/'eval.json')
    spec=importlib.util.spec_from_file_location('rig',campaigns[5]/'holdout/plant.py')
    rig=importlib.util.module_from_spec(spec);spec.loader.exec_module(rig)
    x=np.array(data['held']['x'])
    out={}
    for hz in (4800,9600):
        original=rig.trace('psi',x,hz)
        times=(original['q'][:,:-1]>.006).argmax(1)
        idx=np.flatnonzero(times>0)
        xx=x[idx]
        k=times[idx]-1
        records={}
        for amount in (0.,-12.):
            kick=np.column_stack([k,np.full(len(k),amount)])
            ref=rig.trace('psi',xx,hz,kick)
            assert np.array_equal(ref['v'][np.arange(len(k)),k+1],original['v'][idx,k+1]+amount)
            results={}
            for arm in ('learn3','geometry'):
                model=lock['programs'][lock['deployed'][arm]]
                a=fast(model,xx,hz,kick)[0]
                errors=scores(a,ref)
                if amount==0:
                    assert np.allclose(errors,np.array(data['held'][str(hz)][arm]['errors'])[idx],atol=1e-10)
                results[arm]=errors.tolist()
            records[str(amount)]=dict(errors=results,unloaded=((ref['q'][:,:-1]>0)&(ref['f']==0)).sum(1).tolist())
        out[str(hz)]=dict(idx=idx.tolist(),k=k.tolist(),records=records)
    return out

if __name__=='__main__':
    assert not (R/'pulse.json').exists()
    start=time.monotonic()
    results=main()
    write(R/'pulse.json',dict(rows=results,seconds=time.monotonic()-start,parent=sha(R/'eval.json')))
