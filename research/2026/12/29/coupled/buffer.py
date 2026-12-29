"""Add a separate rigid non-penetration row below the compliant carcass, never shrink the rim."""
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'air128.cpp').read_text().replace('WheelConstraint rows[20]','WheelConstraint rows[28]')
s=s.replace('V lever,bool link,int kind){','V lever,bool link,int kind,bool rigid=false){')
s=s.replace('const double k=link?-par[15]:-par[14];','const double k=rigid?0.:(link?-par[15]:-par[14]);')
s=s.replace('    add(j,Z,(h.p+road).z,road,false,1);','''    add(j,Z,(h.p+road).z-.0008,road,false,1);
    add(j,Z,(h.p+road).z-.00015,road,false,1,true);''')
s=s.replace('     add(j,n,gap,pt,false,2);','''     // Offset represents residual compressed rubber in front of the rigid
     // hoop. par[28] is unused by the old progressive stop in this branch.
     add(j,n,gap-par[28],pt,false,2);
     add(j,n,gap-.00015,pt,false,2,true);''')
assert 'bool rigid=' in s and 'gap-par[28]' in s
(p/'stop.cpp').write_text(s)
