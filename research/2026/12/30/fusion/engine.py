"""Reproduce Top unmodified first, then independently install each mechanism."""
from pathlib import Path
import sys,runpy,json,hashlib,importlib
here=Path(__file__).resolve().parent
prior=here.parent/'2026-12-30-contact'
sys.path.insert(0,str(prior))
from unilateral import run
def solve(hull,arm,scale):
    inactive=arm.startswith('intact')
    shear=arm.startswith('shear') or inactive
    fracture=arm.startswith('snap') or shear
    arm=arm.replace("snap","drive",1)
    tune=arm.startswith('drive')
    assert (tune or shear or arm in ('control','foot','frame','joint')) and scale in (1,2,4,8)
    path=here/'solver'/((arm.replace('drive','snap') if fracture else arm)+str(scale))
    if path.exists():raise FileExistsError(path)
    run.HERE=path.parent
    original=run.run
    def execute(p,h,dest):
        text=run.source()
        assert hashlib.sha256(text.encode()).hexdigest()==json.loads((prior/'solver/top1/solve.json').read_text())['source_sha256']
        for plugin,arms in [('patch',('foot','joint')),('roof',('frame','joint'))]:
            if arm in arms or tune or shear:
                text=runpy.run_path(str(here/(plugin+".py")))["transform"](text)
        if tune:
            steer,grip=map(int,arm[5:].split('_'))
            assert abs(steer)<=50000 and abs(grip)<=100000
            text=text.replace('double delta=cmd[i*4+n*2],',f'double delta=cmd[i*4+n*2]*(n==0?{1+steer/1e6}:1.),')
            text=text.replace('const double lateral_stiffness=C*corner',f'const double lateral_stiffness={1+grip/1e6}*C*corner')
        if shear:
            m=runpy.run_path(str(here/'patch.py'))
            c=int(arm[6:] if inactive else arm[5:])/1000
            assert 0<c<=1
            revised=m['_OLD_TIRE']+'\n   const RoadPatch contact=load>0?roadPatch(a,ring,h.p,low):RoadPatch{};'
            text=text.replace(m['_NEW_TIRE'],revised)
            text=text.replace(m['_NEW_FRICTION'],m['_OLD_FRICTION'])
            text=text.replace(m['_NEW_WRENCH'],m['_OLD_WRENCH']+"""
   // Aggregate forces and effective rolling radius fixed to the calibrated law.
   // Add the local shear couple about the center of pressure. Net force unchanged.
   V spin={};
   for(int k=0;k<contact.count;k++){
    V delta=contact.arm[k]-contact.center;
    const double cap=load*contact.share[k]*grip;
    const double site=cap*tanh(-(across.dot(w.cross(delta))+lat)*(C*corner*upright+3000.*(1.-upright))/(grip*load));
    spin=spin+delta.cross(across*site);
   }
   T=T+spin*"""+str(c)+";")
        if fracture and not inactive:text=runpy.run_path(str(here/"fracture.py"))["transform"](text)
        run.source=lambda:text
        original(p,h,path.name)
    run.run=execute
    sys.argv=['traction.py',str(hull),'hullsoft',str(scale),'top']
    runpy.run_path(str(prior/'traction.py'))
if __name__=='__main__':solve(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
