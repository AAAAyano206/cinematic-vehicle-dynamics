from invent import *
import rigs,time,sys
def run(tag):
    start=time.monotonic()
    out=[]
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'step.so'
        build(path);load(path)
        for task in ('spring','drive','stop'):
            for seed in (7201,7202):
                x,p,q=inputs(seed)
                xx=np.vstack((x,p[:24]))
                m,log=research(xx,rigs.trace(task,xx,4800))
                truth=readout(rigs.trace(task,q,4800),4800)
                metrics={name:evaluate(prog,q,truth)for name,prog in m.items()}
                row=dict(task=task,seed=seed,metrics=metrics,
                    histories={k:dict(accepted=[a['phase']for a in v['actions']if a['accepted']],
                        validation=v['result'],slot=v['slot'],focus=v['focus'])for k,v in log.items() if k!='clean'})
                print(task,seed,[(k,round(v['loss'],5),v['bad'])for k,v in metrics.items()],flush=True)
                out.append(row)
    write(OUT/(tag+'.json'),dict(rows=out,seconds=time.monotonic()-start))
if __name__=='__main__':run(sys.argv[1])
