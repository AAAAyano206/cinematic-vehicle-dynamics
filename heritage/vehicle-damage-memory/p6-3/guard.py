"""Audit every vertex envelope, request the next take only on a failed check."""
import json,sys
from pathlib import Path
def audit(path):
 frames=json.loads(path.read_text())['frames']
 assert len(frames)==480
 lip=[(i,z['b'].get('lip',{})) for i,z in enumerate(frames)]
 large=[i for i,q in lip if q.get('pixels',0)>10000]
 floor=[i for i,q in lip if q.get('min_y',0)<-1e-5]
 free=[i for i,q in lip if q.get('free')]
 return dict(camera_clip=large,ground=floor,release=free[0] if free else None,visible=sum(q.get('pixels',0)>15 for i,q in lip),rerender=bool(large or floor))
if __name__=='__main__':
 dest=Path(sys.argv[1]);data={p.stem:audit(p) for p in map(Path,sys.argv[2:])}
 dest.write_text(json.dumps(data,indent=2)+'\n')
 print([n for n,v in data.items() if v['rerender']])
