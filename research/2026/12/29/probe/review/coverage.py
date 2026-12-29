"""After disclosure replay the intervention only, never change a frozen arm."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(D/'holdout'),str(D.parent/'2026-12-29-events/code')]
from common import *
from plant import trace
p=read(D/'results/predictions.json')
for row,seed in zip(p['rows'],[s for a in p['seeds']for s in np.random.SeedSequence(a).spawn(2)]):
    x,pool,_=inputs(seed)
    for arm,r in row['log']['observations'].items():
        X=np.vstack([x,pool[:24]])[r['ids']]
        k=np.array(r['times']);kick=np.column_stack([k,r['impulse']])
        b=trace(row['task'],X,4800)
        a=trace(row['task'],X,4800,kick)
        idx=k[:,None]+1+np.arange(384)
        df=(a['f']-b['f'])[np.arange(12)[:,None],idx]
        assert np.allclose(df[:,::12]/kick[:,1,None]/10000,np.array(r['response'])[:,:,2])
        print(row['task'],arm,'steps',min(k),max(k),'force response > 1e-6 N',int((abs(df).max(1)>1.e-6).sum()),'of 12')
