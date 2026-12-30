import json,sys,subprocess,time,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
p=d/'results'
name=sys.argv[1]
target=p/(name+'-physical.json')
assert not target.exists()
src=p/(name+'.json')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
payload=json.loads(src.read_text())
assert all(sha(d/k)==h for k,h in payload['code'].items())
cmd=[sys.executable,'-B',str(d/'regression.py'),'--actions',str(src)]
for j in (1,2,3):
    for alt in ['noquery','nofit','double','reset','plain']+(['prior'] if j>1 else []):
        cmd+=['--compare',name+'full'+str(j),name+alt+str(j) if alt!='prior' else name+'full'+str(j-1)]
start=time.monotonic()
result=json.loads(subprocess.check_output(cmd))
result.update(seconds=time.monotonic()-start,source=sha(src),bridge=sha(d/'regression.py'))
target.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
print(result['seconds'],str(result['comparisons'])[:350])
