"""Separate the road contact penalty scale from structural yield and column stiffness.
Each generated kernel changes the same single term, without changing the carried top shape."""
from pathlib import Path
d=Path(__file__).resolve().parent
s=(d/'layer128.cpp').read_text()
key='contact[i]=contact_k*clamp(1.+alpha*approach,.015,4.);'
assert s.count(key)==1
for factor in [4,12,36,108]:
 # Keep approach and unloading laws. Penalty acts on remaining floor overlap.
 (d/f'floor{factor}.cpp').write_text(s.replace(key,key.replace('=contact_k',f'={factor}.*contact_k')))
