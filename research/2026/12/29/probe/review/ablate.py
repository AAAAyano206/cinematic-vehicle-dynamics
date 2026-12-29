"""Post-reveal exact same-parent intervention on the emitted gradient code."""
import sys, tempfile, hashlib
from pathlib import Path
D=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(D),str(D.parent/'2026-12-29-events/code'),str(D/'holdout')]
import state,plant
from runtime import *
from metric import readout,decode,encode
from judge import measures,improves
p=read(D/'results/predictions.json')
y=read(D/'results/truth.json')
ensure(sha(D/'results/predictions.json')==y['lock'],'pred')
out={}
with tempfile.TemporaryDirectory() as tmp:
    so=Path(tmp)/'test.so';build(so);load(so)
    for g,name in [(2,'second'),(3,'third')]:
        # Suppress only the derivative in this generation. In particular,
        # generation 2 remains factual when testing generation 3.
        code=(D/'state.py').read_text()
        line='for keys,c in rule[\'derived\']:'
        assert code.count(line)==1
        module={}
        exec(compile(code.replace(line,f"for keys,c in ([] if generation=={g} else rule['derived']):"),'isolated','exec'),module)
        records=[]
        seeds=[s for seed in p['seeds']for s in np.random.SeedSequence(seed).spawn(2)]
        for row,seed in zip(p['rows'],seeds):
            x,pool,q=inputs(seed);xx=np.vstack([x,pool[:24]])
            methods,history=module['research'](xx,plant.trace(row['task'],xx,4800),row['log']['observations']['active']['modes'],True)
            prior='first' if g==2 else 'second'
            assert digest(methods[prior])==row['models'][prior]['expression']
            z,bad,_=rollout(methods[name],q)
            h=hashlib.sha256()
            for k in ('q','v','f'):h.update(np.ascontiguousarray(z[k],dtype='<f8').tobytes())
            records.append(dict(changed=h.hexdigest()!=row['models'][name]['hash'],bad=bad,
                candidate_change=digest(history[name]['trials'])!=digest(row['log'][name]['trials']),
                obs=encode(readout(z,4800))))
        stats=measures(decode([o['obs']for o in records]).reshape(4,2,64,7).repeat(2,1),decode(y['y']))[0]
        original=read(D/'results/scores.json')['tables'][name]
        out[name]=dict(records=records,strict=int(improves(original,stats)[1].sum()),reverse=int(improves(stats,original)[1].sum()),stats=stats)
        print(name,sum(r['candidate_change']for r in records),sum(r['changed']for r in records),out[name]['strict'],out[name]['reverse'])
write(D/'results/ablation.json',out)
