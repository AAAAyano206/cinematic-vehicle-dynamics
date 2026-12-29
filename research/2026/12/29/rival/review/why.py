"""Report the proposal bottleneck without relaxing acceptance."""
import json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parents[1]
rows=json.loads((D/'results/predictions.json').read_text())['rows']
for mode in ('active','disagree','amplitude','distance','random','passive'):
    tests=better=screen=chosen=0
    losses=np.zeros(6,dtype=int)
    for r in rows:
        L=r['log'] if mode=='active' else r['log'][mode]
        for g in ['first','second','third']:
            s=L[g];prior=s['prior'];chosen+=int(s['decision']!=0)
            for idx,v,ok in s['interventions']:
                tests+=1;screen+=ok
                if v['loss']<prior['loss']:
                    better+=1
                    losses+=np.array(v['mean'])>np.array(prior['mean'])+1.e-10
    print(mode,tests,better,screen,chosen,losses)
