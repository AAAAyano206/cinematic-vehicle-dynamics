"""Sensitivity to plastic hardening in the unilateral roof. No measured material claim."""
import sys,json,subprocess
from unilateral import kernel,run,d
if len(sys.argv)>1:
    ratio=int(sys.argv[1])
    scale=int(sys.argv[2])
    assert 20<=ratio<=200 and scale in (1,2,4,8)
    run.source=lambda:kernel().replace("hard=42500.","hard="+str(425.*ratio))
    run.PRESETS['sheet'+str(ratio)]=(0.,0.,0.,1.,0.)
    run.run('sheet'+str(ratio),4800*scale,'sheet%d-x%d'%(ratio,scale))
else:
    def result(name):return json.loads((d/'solver'/name/'solve.json').read_text())
    guide=result('test4')
    assert result('contact1')['inverted_m']<guide['inverted_m']
    rows=[]
    for r in [80,60,40,20,120,150]:
        name='sheet%d-x1'%r
        if not (d/'solver'/name).exists():
            subprocess.run([sys.executable,'-B',__file__,str(r),'1'],check=True)
        t=result(name)
        rows.append(dict(ratio=r,distance=t['inverted_m'],start=t['metrics']['inverted_from'],
                         permanent=t['metrics']['total_mm'],roof=t['metrics']['geometry']['roof']['min_mm'],
                         keep=t['events']==guide['events'] and t['inverted_m']>=guide['inverted_m']-.1 and t['metrics']['total_mm']<195))
    (d/'sweep.json').write_text(json.dumps(rows,indent=2)+'\n')
