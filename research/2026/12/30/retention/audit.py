import runpy
from pathlib import Path
env=runpy.run_path(str(Path(__file__).with_name('learn.py')))
globals().update({k:v for k,v in env.items() if not k.startswith('__')})
lock=read(OUT/'lock.json')
ev=read(OUT/'eval.json')
assert ev['lock']==sha(OUT/'lock.json')
print(ev['seconds'])
for h,d in ev['extra']['tests'].items():
    p=d['paired']
    print(h,p['order'],p['separated'],len(p['inputs']))
    delta=np.array(p['delta'])
    err=abs(np.array(p['pred'])-delta)
    for ids in p['ids']:
        print('errors',err[:,ids].mean(1))
    for name,r in d['arms'].items():
        print(name,r['bad'],sum(r['switches']),np.mean(r['errors'],0))
r=lock['rows'][key]
for name in ('learn','cut','reset'):
    keys=[t['k'] for z in r['runs'] if z['arm']==name for t in z['trials']]
    assert len(keys)==18
    print(name,len(set(keys)))
case=ev['rows'][int(key)]
def get(name):return case['models'][case['arms'][name]]
for a,b in [('learn3','start'),('learn3','cut3'),('learn2','cut2')]:
    print(a,b,improves(get(a)['table'],get(b)['table'])[1].sum())
    for f in ('griderrors','errors'):
        delta=np.array(get(a)[f])-get(b)[f]
        print(f,(delta>0).any(1).sum(),delta.max(0))
