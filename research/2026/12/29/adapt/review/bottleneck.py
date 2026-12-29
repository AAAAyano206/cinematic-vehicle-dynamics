"""Which observations get through the proposal, selection and deployment stages?"""
from pathlib import Path
import json,numpy as np
p=json.loads((Path(__file__).resolve().parents[1]/'results/predictions.json').read_bytes())
def diff(a,b):return sum(x!=y for x,y in zip(a,b))
for row in p['rows']:
    L=row['log']
    for name in ['distance','random']:
        def basis(k):return np.array([v['coeff']for v in L['observations'][k]['modes']])
        # Unoriented mode alignment, preserved singular ordering.
        print(row['task'],name,'mode cosine',np.abs(basis('active')@basis(name).T).diagonal().round(4))
        for g in ['first','second','third']:
            a=L[g];b=L[name][g]
            count=diff([t['program']for t in a['trials']],[t['program']for t in b['trials']])
            print(g,'candidate changes',count,'decisions',a['decision'],b['decision'],
             'deploy changes',diff(a['guarded'],b['guarded']),'obs changes',diff(row['models'][g]['obs'],row['models'][name+g]['obs']))
