"""Factorial test of tire and roof contact coordinates on rotational feedback."""
from pathlib import Path
import sys
env=Path(__file__).with_name('envelope.py')
arm=sys.argv.pop()
assert arm in ('road','top','both','matched')
tag=arm
if arm=='matched' and len(sys.argv)>4:
    raw=sys.argv.pop()
    if raw.startswith('steer'):
        ppm=int(raw[5:])
        assert abs(ppm)<=2000
        tag=f'steer{ppm}-x'
        angle=1+ppm*1e-6
    else:
        stiffness=int(raw)
        assert 0<stiffness<=400
        tag='rubber%d-x'%stiffness
src=env.read_text()
src=src.replace('run.source=build','''def feedback():
    s=build()
    if arm in ('road','both','matched'):
        # Same friction resultant, application at the compressed sole.
        assert s.count('T=T+low.cross(road)')==1
        s=s.replace('T=T+low.cross(road)','T=T+(low+Z*clamp(-h.p.z-low.z,0.,.117)).cross(road)')
    if arm in ('top','both','matched'):
        # Normal moment unchanged, tangential reaction applied at the
        # compressed interface, bounded independently of permanent damage.
        assert s.count('apply_net(arm,force);')==1
        s=s.replace('apply_net(arm,force);','apply_net(arm+Z*clamp(penetration,0.,.032),force);')
    if arm=='matched':
        s=s.replace('V tirevel=h.v+w.cross(low),','V tirevel=h.v+w.cross(low+Z*clamp(-h.p.z-low.z,0.,.117)),')
        s=s.replace('material_velocity=velocity+omega.cross(arm)-','material_velocity=velocity+omega.cross(arm+Z*clamp(penetration,0.,.032))-')
    if tag.startswith('steer'):
        s=s.replace('double delta=cmd[i*4+n*2],','double delta=cmd[i*4+n*2]*(n==0?'+str(angle)+':1.),')
    elif tag!=arm:
        # Secondary spring only when compressed beyond 46 mm. No steering change.
        s=s.replace('   onRoad+=load;', '   load+='+str(stiffness*1000.)+'*max(0.,-h.p.z-low.z-.046);onRoad+=load;')
    return s
run.source=feedback''').replace('hull.stem+mode[4:]+str(scale)','tag+str(scale)')
exec(compile(src,str(env),'exec'))
