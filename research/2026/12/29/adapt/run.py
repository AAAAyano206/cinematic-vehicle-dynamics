"""Same blind harness, standalone experiment folder with its own commitments and locks."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.append(str(here.parent/'2026-12-29-events/code'))
"""Sealed event experiments. Publish predictions before resolving any query."""
from common import *
from runtime import build
import hashlib,time,os
from metric import readout,encode
from judge import assess

def batch(seeds):
    ensure(len(set(seeds))==len(seeds)==2 and all(0<a<2**128 for a in seeds),'seed count')
    ensure([hashlib.sha256(str(n).encode()).hexdigest()for n in seeds]==
           (ROOT/'commit.sha256').read_text().split(),'seed commitment')
    for seed in seeds:yield from zip(['iota','zeta'],np.random.SeedSequence(seed).spawn(2))

def check(a,hz):
    f,q,v=a['f'],a['q'],a['v']
    ensure(np.allclose(np.diff(q),v[:,1:]/hz,atol=1e-10) and
           not np.any(f[q[:,:-1]<=0]) and np.isfinite(v).all() and
           np.isfinite(f).all() and np.all(f>=0),'rig')

def cases(data,trace,reveal=False,save=False):
    out=[]
    with tempfile.TemporaryDirectory()as tmp:
        folder=Path(tmp)
        build(folder/'dynamics.so')
        for j,(t,s) in enumerate(data):
            x,p,q=inputs(s);xx=np.vstack([x,p[:24]])
            a=trace(t,xx,4800);check(a,4800)
            from probe import experiment
            (folder/'probe.json').unlink(missing_ok=True)
            write(folder/'probe.json',experiment(xx,a,trace,t))
            np.savez(folder/'support.npz',x=xx,query=q,**a)
            (folder/'receipt.json').unlink(missing_ok=True)
            subprocess.run([sys.executable,'-B',str(ROOT/'worker.py'),str(folder)],cwd=folder,check=True)
            row=read(folder/'receipt.json')
            row.update(task=t,coordinates=digest([xx.tolist(),q.tolist()]))
            print(j,t,'limits',[(k,m['bad'])for k,m in row['models'].items()if m['bad']],flush=True)
            if not reveal:out.append(row);continue
            ensure(row==reveal[j],'changed forecast')
            truths=[]
            for hz in (4800,9600):
                b=trace(t,q,hz);check(b,hz)
                truths.append(readout(b,hz).reshape(2,64,7))
                if save and hz==4800:
                    # Save one difficult case and one typical recontact or noncontact.
                    e=truths[-1].reshape(-1,7)
                    m=np.array(row['models']['second']['obs'])
                    error=np.where(np.isfinite(e[:,4])!=(m[:,4]>=0),320.,
                                   abs(np.nan_to_num(e[:,4],nan=-1)-m[:,4]))
                    ids=np.unique([int(np.argmax(error)),int(np.argmax(np.isfinite(e[:,4]))),0])
                    samples={'indices':ids,'query':q[ids]}
                    for name in ('truth','second','third','kernel','cut','start'):
                        src=b if name=='truth'else np.load(folder/(name+'.npz'))
                        for k in ('q','v','f'):samples[name+'_'+k]=src[k][ids]
                        if name!='truth':src.close()
                    with (OUT/f'case-{j}.npz').open('xb')as fp:np.savez_compressed(fp,**samples)
            out.append(encode(np.stack(truths).transpose(1,0,2,3).reshape(4,64,7)))
    return out

def main(stage):
    start=time.monotonic()
    if stage=='dev':
        from development import trace
        grid=[(t,s)for t in ('spring','drive','stop')for s in (7201,7202)]
        rows=cases(grid,trace)
        truth=cases(grid,trace,rows)
        scores=assess(rows,truth)
        write(OUT/'development.json',dict(scores=scores,seconds=time.monotonic()-start,
              formulations=[{k:m['expression'] for k,m in row['models'].items()}for row in rows]))
        return
    if stage=='seal':return write(ROOT/'seal.json',manifest())
    ensure(read(ROOT/'seal.json')==manifest(),'source lock')
    sys.path.append(str(ROOT/'holdout'))
    from plant import trace
    p=OUT/'predictions.json'
    if stage=='predict':
        seeds=list(map(int,sys.stdin.read().split()))
        result=cases(batch(seeds),trace)
        write(p,dict(seeds=seeds,rows=result,seconds=time.monotonic()-start))
        return write(OUT/'lock.json',dict(predictions=sha(p),source=sha(ROOT/'seal.json')))
    ensure(read(OUT/'lock.json')==dict(predictions=sha(p),source=sha(ROOT/'seal.json')),'prediction lock')
    data=read(p)
    ensure(stage in ('reveal','replay'),'stage')
    y=cases(batch(data['seeds']),trace,data['rows'],stage=='reveal')
    if stage=='replay':
        ensure(y==read(OUT/'truth.json')['y'],'physical replay')
        print('exact',time.monotonic()-start)
        return
    write(OUT/'truth.json',dict(y=y,lock=sha(p)))
    result=assess(data['rows'],y,True)
    write(OUT/'scores.json',dict(**result,seconds=time.monotonic()-start))
# independent seal
import trial
ROOT=here
OUT=ROOT/'results'
def manifest():
    ensure(trial.manifest()==read(here.parent/'2026-12-29-events/seal.json'),'parent source changed')
    return {**trial.manifest(),**{str(p.relative_to(here.parent.parent)):sha(p)
              for p in [*sorted(here.glob('*.py')),here/'plan.md',here/'commit.sha256',
                          here/'holdout/plant.py',here/'holdout/physics.md',here/'runner.cpp',here.parent/'2026-12-29-events/extension/discover.py']}}
if __name__=='__main__':main(sys.argv[1])
