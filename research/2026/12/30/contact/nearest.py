"""Only original samples bear load. Empty, invisible control anchors are forbidden."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text().replace('owner=envelope.argmax(1)','owner=dist.argmin(1)').replace('h-envelope.max(1)','h-envelope[np.arange(len(owner)),owner]').replace('            v=np.vstack([v,nodes[j]-[0,0,.56]])','            assert len(v)>4').replace('contact30/anchor.json','contact30/nearest.json')
Path(sys.argv[2]).write_text(s)
