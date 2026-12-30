from pathlib import Path
import json,sys
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'solver'))
import run
best=json.loads((d/'search.json').read_text())['selected']
assert best and best['key']=='test4'
run.PRESETS['test4']=(0.,0.,.014,best['ratio'],0.)
scale=int(sys.argv[1])
assert scale in (2,4,8)
name='test4-x'+str(scale)
assert not (d/'solver'/name).exists()
run.run('test4',4800*scale,name)
