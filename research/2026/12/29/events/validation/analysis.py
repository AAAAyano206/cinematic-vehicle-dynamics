"""Cross-check all event studies. Count each material pair only once per frequency."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'code'))
from judge import assess,improves
from common import read,sha
for folder in [base,base/'extension',base/'latent']:
    for path,stamp in read(folder/'seal.json').items():assert sha(base.parent/path)==stamp
    d=folder/'results'
    p=read(d/'predictions.json');y=read(d/'truth.json');s=read(d/'scores.json')
    lock=read(d/'lock.json')
    assert lock['predictions']==sha(d/'predictions.json')==y['lock']
    assert lock['source']==sha(folder/'seal.json')
    data=assess(p['rows'],y['y'])
    assert data['tables']==s['tables']
    print(folder.name,'arms',len(s['tables']),'forecast + reveal s',p['seconds'],s['seconds'])
    for k in ['start','first','second','third','cut','cut3','clean','clean3','frozen','frozen3','restart','restart3','fixed','kernel']:
        A=s['tables'][k]
        print(k,*np.round(np.array(A['stats'])[...,0].mean((0,1)),7),
            *[np.array(A[m])[:,::2,4].sum()for m in ('fn','fp')],sum(A['clipped']))
    for k,c in [('first','start'),('second','first'),('third','second'),('second','cut'),('third','cut3')]:
        a,b=s['tables'][k],s['tables'][c]
        changed=[r['models'][k]['hash']!=r['models'][c]['hash'] for r in p['rows']]
        print(k,c,'strict',improves(a,b)[1].sum(),'changed groups',changed)
    if folder!=base:assert all(r['models']['start']==r['models']['old1'] for r in p['rows'])
    for clk in [0,1]:
        print('clock',clk,'recontact count',np.array(s['truth_counts'])[:,clk::2,4].sum(1))
        for k in ['start','second','third']:
            a=s['tables'][k]
            n=np.array(a['matched'])[:,clk::2]
            e=np.array(a['mae'])[:,clk::2]
            print(k,'counts',n.sum((0,1)),'matched mae',np.round((e*n).sum((0,1))/np.maximum(1,n.sum((0,1))),5))
