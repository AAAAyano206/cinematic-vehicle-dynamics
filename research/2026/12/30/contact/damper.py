"""A second mechanism after the hardening-only family failed slide retention."""
import sys,json,subprocess
from unilateral import kernel,run,d
if len(sys.argv)>1:
    ratio=int(sys.argv[1])
    scale=int(sys.argv[2])
    assert 10<=ratio<=400 and scale in (1,2,4,8)
    run.source=lambda:kernel().replace('damp[i]=.045*','damp[i]='+str(.00045*ratio)+'*')
    run.PRESETS['damper'+str(ratio)]=(0.,0.,0.,1.,0.)
    run.run('damper'+str(ratio),4800*scale,'damper%d-x%d'%(ratio,scale))
else:
    assert not any(row['keep'] for row in json.loads((d/'sweep.json').read_text()))
    rows=[]
    for r in [50,25,10,150,200,300,400]:
        name='damper%d-x1'%r
        if not (d/'solver'/name).exists():
            subprocess.run([sys.executable,'-B',__file__,str(r),'1'],check=True)
        t=json.loads((d/'solver'/name/'solve.json').read_text())
        rows.append(dict(ratio=r,distance=t['inverted_m'],start=t['metrics']['inverted_from'],
                         permanent=t['metrics']['total_mm'],roof=t['metrics']['geometry']['roof']['min_mm'],
                         keep=t['events']==[109,182,339] and t['inverted_m']>=22.0 and t['metrics']['total_mm']<195))
    (d/'damping.json').write_text(json.dumps(rows,indent=2)+'\n')
