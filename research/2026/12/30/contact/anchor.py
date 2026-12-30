"""Rest-space member envelopes. No frame-dependent floor projection or point deletion."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
s=s.replace('    owner=dist.argmin(1)', '''    slope=.18
    # Roof sheet stays below its support for all near-inverted tilts with tan(angle)<=slope.
    radial=np.hypot(f[:,None]-nodes[:,0],l[:,None]-nodes[:,1])
    envelope=nodes[:,2]-slope*radial
    owner=envelope.argmax(1)
    correction=np.maximum(0.,h-envelope.max(1))''')
s=s.replace('gap[patch]=0.', '''gap[patch]=correction[patch]
    print('rest shifts mm',np.percentile(gap[patch]*1000,[0,50,90,99,100]))''')
s=s.replace("v=np.stack([f,l,h-.56],1)[group].astype(float)","""v=np.stack([f,l,h-gap-.56],1)[group].astype(float)
            v=np.vstack([v,nodes[j]-[0,0,.56]])""").replace('v[ConvexHull(v).vertices].tolist()', 'v[ConvexHull(v,qhull_options="QJ").vertices].tolist() if len(v)>4 else v.tolist()').replace('contact30/hull.json','contact30/anchor.json')
Path(sys.argv[2]).write_text(s)
