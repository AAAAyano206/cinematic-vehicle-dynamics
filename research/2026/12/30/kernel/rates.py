"""Paired measurement diagnostic, never a replacement for the registered judge."""
import time,json
from pathlib import Path
import numpy as np
from regression import grammar as g
D=Path(__file__).parent
def experiment():
    t=time.monotonic()
    source=D/'results/splitfit.json'
    d=json.loads(source.read_text())
    c=g.lab.check
    row,_,q,trace,y=list(c.cases())[21]
    assert row['task']=='psi'
    hz=(4800,9600)
    def readings(b,h):
        return c.readout(b,h).reshape(2,64,7)
    truth=[trace('psi',q,h)for h in hz]
    assert np.allclose(y,np.stack([readings(a,h)for a,h in zip(truth,hz)],1).reshape(4,64,7),atol=1e-10,rtol=0,equal_nan=True)
    histories={}
    for name in ('start','full1','full2','full3'):
        m=d['programs'][d['deployed'][name]]
        states=[g.lab.integrate(m,q,h)[0] for h in hz]
        obs=[readings(a,h)for a,h in zip(states,hz)]
        fixed=c.measures(np.repeat(obs[0],2,axis=0),y)[0]
        native=c.measures(np.stack(obs,axis=1).reshape(4,64,7),y)[0]
        record=dict(fixed=fixed,native=native,errors=[g.scores(a,b).mean(0).tolist()for a,b in zip(states,truth)])
        if histories:
            for method in ('fixed','native'):
                record[method+'_strict']=g.lab.improves(record[method],prev[method])[1].tolist()
            print(name,record['fixed_strict'],record['native_strict'],[e[2]for e in record['errors']])
        histories[name]=prev=record
    for k,r in histories.items():
        if k!='start':
            original=json.loads((D/'results/splitfit-fixed.json').read_text())['comparisons'][k][0]
            assert sum(r['fixed_strict'])==original['strict']
    return dict(seconds=time.monotonic()-t,source=g.sha(source),records=histories)
if __name__=='__main__':
    f=D/'results/rates.json'
    assert not f.exists()
    f.write_text(json.dumps(experiment(),allow_nan=False,indent=1)+'\n')
