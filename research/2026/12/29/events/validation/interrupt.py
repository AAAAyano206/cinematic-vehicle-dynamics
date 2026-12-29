"""Post-reveal intervention: clamp all deployed registers, hold fitted coefficients fixed."""
import sys,copy,hashlib
from pathlib import Path
D=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(D/'latent'),str(D/'code')]
from runtime import *
from metric import readout,decode,encode
from judge import measures,improves

def adapt(t):
    return t if type(t)==int else (t[0],adapt(t[1]),adapt(t[2]),t[3])

def check():
    d=D/'latent'/'results'
    obj=read(d/'predictions.json')
    truth=decode(read(d/'truth.json')['y'])
    tasks=[x for seed in obj['seeds']for x in np.random.SeedSequence(seed).spawn(2)]
    report={}
    for key in ['first','second','third']:
        full=[];off=[];topology=[]
        for seed,row in zip(tasks,obj['rows']):
            q=inputs(seed)[2]
            rules=copy.deepcopy(row['log'][key]['guarded'])
            for r in rules:r['terms']=list(map(adapt,r['terms']))
            z,bad,_=rollout(rules,q)
            h=hashlib.sha256()
            for k in ('q','v','f'):h.update(np.ascontiguousarray(z[k],dtype='<f8').tobytes())
            ensure(h.hexdigest()==row['models'][key]['hash'],'factual mismatch')
            full.append(readout(z,4800))
            detail=[]
            for rule in rules:
                memory=rule.get('memory',[])
                detail.append(memory)
                # Input 6 is true only in contact, gate 2 only out of contact.
                # Their product is identically zero for every finite state.
                rule['memory']=[(6,rate,2)for _,rate,_ in memory]
            z,bad,_=rollout(rules,q)
            obs=readout(z,4800)
            topology.append(dict(system=row['task'],registers=detail,clipped_off=bad,
                         changed=int(np.any(np.array(encode(obs))!=np.array(encode(full[-1])),axis=1).sum())))
            off.append(obs)
        a,b=[measures(np.array(o).reshape(4,2,64,7).repeat(2,axis=1),truth)[0]for o in (full,off)]
        gain,strict=improves(a,b)
        report[key]=dict(topology=topology,full=a,clamped=b,strict=int(strict.sum()))
        print(key,strict.sum(),sum(x['changed']for x in topology),sum(x['clipped_off']for x in topology),
              [np.mean(np.array(s['stats'])[...,0],axis=(0,1)).tolist()for s in (a,b)])
    write(d/'intervention.json',report)
with tempfile.TemporaryDirectory()as tmp:
    dll=Path(tmp)/'runtime.so'
    build(dll);load(dll);check()
