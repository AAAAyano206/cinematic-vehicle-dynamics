"""Keep the legacy numeric convention intact, remap solver R,L to named L,R channels."""
from pathlib import Path
import numpy as np, json,sys,shutil
root=Path(__file__).resolve().parents[1]
d=root/'dynamics';target=Path(sys.argv[1]);target.mkdir(exist_ok=True)
for n in range(42,47):
    for suffix in ('a','b','pulse'):
        shutil.copyfile(d/f'{n}{suffix}.csv',target/f'{n+5}{suffix}.csv')
    f=d/f'{n}structure.csv'
    a=np.loadtxt(f,delimiter=',',skiprows=1)
    b=a.copy()
    b[:,12:20]=a[:,[13,12,15,14,17,16,19,18]]
    assert np.allclose(b[:,16:].sum(axis=1),b[:,9])
    assert np.allclose(b[:,12:16].max(axis=1),b[:,8])
    np.savetxt(target/f'{n+5}structure.csv',b,header=f.open().readline().strip(),comments='',delimiter=',',fmt='%.9f')
