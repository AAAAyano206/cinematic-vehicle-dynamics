"""Partition the original high cabin samples by closest member in the 4x4 grid."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
needle='    W=X(weights)'
s=s.replace(needle,'''    owner=dist.argmin(1)
    patch=(cabin>.88)&(h>1.19)
    weights[patch]=np.eye(16)[owner[patch]]
    gap[patch]=0.
    if '--export' in sys.argv:
        from scipy.spatial import ConvexHull
        blocks=[]
        for j in range(16):
            group=(owner==j)&patch
            v=np.stack([f,l,h-.56],1)[group].astype(float)
            blocks.append(v[ConvexHull(v).vertices].tolist())
        Path('../contact30/hull.json').write_text(json.dumps(blocks))
        return
    W=X(weights)''')
Path(sys.argv[2]).write_text(s)
