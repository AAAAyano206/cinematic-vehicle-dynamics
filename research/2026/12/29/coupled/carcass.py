"""Explore a progressive carcass over a solid rim; 'hardstop' is residual layer thickness in m."""
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'stop.cpp').read_text()
key='const double k=rigid?0.:(link?-par[15]:-par[14]);'
assert s.count(key)==1
s=s.replace(key,'''double k=rigid?0.:(link?-par[15]:-par[14]);
   if(kind==2 && !rigid && gap<0.){
    // Footprint and stiffness increase with local compression. Use a secant
    // response rather than applying the maximum stiffness at touchdown.
    double u=clamp(-gap/par[28],0.,1.);
    k*=.012+.988*u*u;
   }''')
for factor in (1,4,128):
 (p/f'rubber{factor}.cpp').write_text(s.replace('>.12?128:1;',f'>.12?{factor}:1;'))
