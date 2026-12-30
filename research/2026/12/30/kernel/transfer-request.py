"""Strip all reference parameters and held-out metrics from a development request."""
from pathlib import Path
import json,hashlib
f=Path(__file__).parent/'results/transfer.json'
raw=f.read_bytes()
data=json.loads(raw)['records']
failures=[]
for index,block in enumerate(data.values()):
    if all(not any(r['modified']for r in rows[1:]) for rows in block.values()):
        failures.append(dict(case=index,training_costs={k:[r['trial_cost']for r in rows]for k,rows in block.items()}))
print(json.dumps(dict(source=hashlib.sha256(raw).hexdigest(),stalled=failures,action='replace' if failures else 'audit')))
