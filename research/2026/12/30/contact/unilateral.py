"""Eliminate the penalty spring, solve normal reaction as a Lagrange multiplier."""
from pathlib import Path
import sys
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'solver'))
import run
from build_kernel import source

def kernel():
    s=source()
    i=s.index('    auto solve_site')
    j=s.index('    largest=max',i)
    s=s[:i]+"""    // Contact enforces projection * (u + delta_p) >= gap.
    // In plastic loading col*u = y0 + hard*p, otherwise p stays fixed.
    if(projection>1e-4 && projection*u<gap[i]){
      const double need=gap[i]/projection;
      new_p=clamp((col[i]*(need+old_p[i])-y0[i])/(hard+col[i]),old_p[i],cap);
      u=need-(new_p-old_p[i]);
    }
"""+s[j:]
    i=s.index('   const double normal=contact[i]')
    j=s.index('   const V material_velocity',i)
    return s[:i]+"""   double reaction=diag[i]*q[i]-damp[i]/dt*old_q[i];
   for(int d=0;d<4;d++)reaction-=edge[i][d]*q[peer[i][d]];
   const double normal=(projection>1e-4 && penetration>=-1e-9)
      ?max(0.,reaction/projection):0.;
"""+s[j:]
if __name__=='__main__':
    scale=int(sys.argv[1])
    assert scale in (1,2,4,8)
    run.source=kernel
    run.PRESETS['unilateral']=(0.,0.,0.,1.,0.)
    run.run('unilateral',4800*scale,'contact'+str(scale))
