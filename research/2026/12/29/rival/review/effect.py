"""Count divergences through the intervention chain, including third-generation identity."""
from pathlib import Path
import json
p=json.loads((Path(__file__).resolve().parents[1]/'results/predictions.json').read_text())
for r in p['rows']:
    m=r['models'];logs=r['log'];a,b=[logs['observations'][k]for k in ['active','disagree']]
    changed=[i for i in range(12) if (a['ids'][i],a['times'][i])!=(b['ids'][i],b['times'][i])]
    print(r['task'], 'accepted',sum(k['accepted']for k in a['programs']),'slots',changed,
          'mode change',a['modes']!=b['modes'])
    for g in ['first','second','third']:
        one=logs[g];two=logs['disagree'][g]
        print(g,'different proposals',sum(i['program']!=j['program']for i,j in zip(one['trials'],two['trials'])),
              'decision',one['decision'],two['decision'],'changed forecasts',
              sum(i!=j for i,j in zip(m[g]['obs'],m['disagree'+g]['obs'])))
