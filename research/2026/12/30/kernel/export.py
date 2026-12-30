"""Only export the already disclosed development controls, never fixed queries."""
from regression import grammar as g
import inspect,jet,sys,json
import numpy as np
from pathlib import Path
p=Path(sys.argv[1])
x=np.array(g.psi_inputs['validation'])
ref=g.lab.rig().trace('psi',x,g.hz)
np.savez(p/'dev.npz',x=x,**{k:ref[k]for k in g.FIELDS})
(p/'base.json').write_text(json.dumps(g.psi0))
(p/'dynamics.py').write_text('import numpy as np\nhz=4800\n'+
    '\n'.join(inspect.getsource(fn)for fn in (jet.vector,jet.fromvector,jet.jet,g.scores)))
