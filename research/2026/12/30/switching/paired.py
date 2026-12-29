from pulse import *

def main():
    # Accumulate impulses by row at each step.
    src=inspect.getsource(integrate).replace("m,x,hz=HZ","m,x,hz,kick")
    marker="        q[:,k+1]=p+v[:,k+1]/hz"
    assert src.count(marker)==1
    ns=dict(np=np,HZ=HZ)
    exec(src.replace(marker,"        for block in np.split(kick,2):v[block[:,0]==k,k+1]+=block[block[:,0]==k,1]\n"+marker),ns)
    fast=ns["integrate"]
    lock=read(R/'lock.json')['rows']['21']
    data=read(R/'eval.json')
    schedule=read(R/'pulse.json')['rows']
    spec=importlib.util.spec_from_file_location('rig',campaigns[5]/'holdout/plant.py')
    rig=importlib.util.module_from_spec(spec);spec.loader.exec_module(rig)
    out={}
    for hz in (4800,9600):
        cfg=schedule[str(hz)]
        x=np.array(data['held']['x'])[cfg['idx']]
        k=np.array(cfg['k'])
        factor=hz//HZ
        kick=np.column_stack([k,np.full(len(k),-12.)])
        release=k+2*factor
        both=np.vstack([kick,np.column_stack([release,np.full(len(k),12.)])])
        # Two row-wise impulses applied to the same integrator before drift.
        src=inspect.getsource(rig.trace)
        line='            next_speed[active] += delta_v[active]'
        assert src.count(line)==1
        src=src.replace(line,line+'\n            next_speed[release==step]+=12.')
        ns=dict(vars(rig),release=release)
        exec(src,ns)
        ref=ns['trace']('psi',x,hz,kick)
        single=rig.trace('psi',x,hz,kick)
        ii=np.arange(len(x))
        assert np.allclose(ref['v'][ii,release+1],single['v'][ii,release+1]+12)
        times=k[:,None]+1+lock['root']['d']*factor+np.arange(4*factor)
        results={}
        for arm in ('learn3','geometry'):
            model=lock['programs'][lock['deployed'][arm]]
            a=fast(model,x,hz,both)[0]
            err=abs(a['f']-ref['f'])
            results[arm]=dict(local=err[ii[:,None],times].mean(1).tolist(),errors=scores(a,ref).tolist())
        out[str(hz)]=dict(results=results,loaded=(ref['f'][ii[:,None],times]>0).sum(1).tolist())
    return out

if __name__=='__main__':
    assert not (R/'paired.json').exists()
    start=time.monotonic()
    results=main()
    write(R/'paired.json',dict(rows=results,seconds=time.monotonic()-start,parent=sha(R/'pulse.json')))
