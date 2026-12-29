"""Post-disclosure locked-model comparison on the same six rigs. No reselection."""
from pathlib import Path
import sys,importlib.util,time
root=Path(__file__).resolve().parents[1]
family,target=map(int,sys.argv[1:])
where=[root,root/'extension',root/'latent']
dest=where[target]
sys.path[:0]=[str(where[family]/('' if family else 'code')),str(root/'code')]
if family:
    import run as trial
else:
    import trial
from common import *
from judge import assess,improves
for folder in where:
    for path,key in read(folder/'seal.json').items():ensure(sha(root.parent/path)==key,'source')
file=dest/'holdout'/['novel.py','rig.py','plant.py'][target]
spec=importlib.util.spec_from_file_location('held',file)
plant=importlib.util.module_from_spec(spec);spec.loader.exec_module(plant)
p=read(dest/'results/predictions.json');y=read(dest/'results/truth.json')
ensure(sha(dest/'results/predictions.json')==y['lock'],'label link')
start=time.monotonic()
if family==target:rows=p['rows']
else:
    stream=[seed for s in p['seeds']for seed in np.random.SeedSequence(s).spawn(2)]
    rows=trial.cases(zip([r['task']for r in p['rows']],stream),plant.trace)
for r,org in zip(rows,p['rows']):
    ensure(r['coordinates']==org['coordinates'],'paired inputs')
    for k in ['kernel','fixed']:ensure(r['models'][k]==org['models'][k],'regression')
    ensure(r['models']['old1'if family else 'first']==org['models']['old1'if target else 'first'],'common parent')
result=assess(rows,y['y'])
record=[]
for r in rows:
    record.append(dict(models={k:v for k,v in r['models'].items() if k in
        ['first','second','third','cut','cut3','clean3','frozen3','restart3']},coordinates=r['coordinates'],
        history_hash=digest(r['log'])))
write(root/f'results/grid-{family}-{target}.json',dict(family=family,target=target,
        rows=record,elapsed=time.monotonic()-start,summary=result['summary'],tables=result['tables']))
