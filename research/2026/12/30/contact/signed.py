"""Independent support-function witness. Requires private scan exports, publishes scalars only."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'2026-12-29-coupled/witness'))
from witness import rotation
out={}
for name,shape,run in [('near','nearest','nearestsoft1'),('hull','hull','hull1'),('dense','dense','dense1'),('bound','anchor','anchorbase1'),('exact','anchor','anchor1')]:
    p=Path(sys.argv[1])/(shape+'.json')
    blocks=json.loads(p.read_text())
    sol=d/'solver'/run
    m=np.load(sol/'motion.npz')
    state=m['teacher']
    R=rotation(state[:,3:6])[:,2]
    support=np.stack([(R@np.array(v).T).min(axis=1) for v in blocks],axis=1)
    gaps=(support+state[:,2,None]+.56-R[:,2,None]*m['surface'][:,0])*1000
    low=gaps.min(axis=1)
    rec=dict(source=hashlib.sha256(p.read_bytes()).hexdigest(),counts=list(map(len,blocks)),worst=float(low.min()),frame=int(low.argmin()),negative=int((low<-.001).sum()))
    if (d/name/'surface.npy').exists():
        scan=np.load(d/name/'surface.npy')[:,0,6]*1000
        diff=np.abs(low-scan)
        rec.update(scan_min=float(scan.min()),worst_difference=float(diff.max()),median_difference=float(np.median(diff)),peak_frame_difference=float(diff[low.argmin()]))
    out[name]=rec
(d/'signed.json').write_text(json.dumps(out,indent=2)+'\n')
