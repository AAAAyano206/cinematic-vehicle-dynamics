"""Extreme supports of the *actual* cabin samples per member, recomputed every substep."""
from unilateral import d,run,kernel,sys
from build_kernel import source
import json,hashlib
from pathlib import Path
hull=Path(sys.argv[1])
mode=sys.argv[2]
scale=int(sys.argv[3])
assert mode in ('hull','hullsoft','hullbase') and scale in (1,2,4,8)
blocks=json.loads(hull.read_text())
assert len(blocks)==16 and all(0<len(v)<250 for v in blocks)
def build():
    s=kernel() if mode=='hull' else source()
    i=s.index('  const double contact_k=')
    j=s.index('  auto record=',i)
    table='  static const V vertices[]={'+','.join('{%s,%s,%s}'%tuple(v) for b in blocks for v in b)+'};\n'
    table+='  static const int count[]={'+','.join(str(len(b)) for b in blocks)+'};\n'
    table+="""  V patch[16];
  int begin=0;
  for (int j=0;j<16;j++){
    patch[j]=nodes[j];
    if(position.z<1.65 && pose.z.z<-.3){
     patch[j]=vertices[begin];
     for(int k=begin+1;k<begin+count[j];k++)
      if(pose(vertices[k]).z<pose(patch[j]).z)patch[j]=vertices[k];
    }
    begin+=count[j];
  }
"""
    s=s[:i]+table+s[i:j].replace('nodes[i]','patch[i]')+s[j:]
    assert s.count('pose(nodes[i]-Z*total)')==1
    s=s.replace('refine=closest>.12?128:1;', 'refine=(closest>.12 && !(cars[0].a.z.z<-.3 && cars[0].p.z<1.8))?128:1;')
    return s.replace('pose(nodes[i]-Z*total)','pose(patch[i]-Z*total)')
run.source=build
run.PRESETS[mode]=(0.,0.,.014,2.625 if mode=='hullsoft' else 1.,0.)
run.run(mode,4800*scale,hull.stem+mode[4:]+str(scale))
