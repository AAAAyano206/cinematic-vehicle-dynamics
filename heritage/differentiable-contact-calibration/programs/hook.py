"""Redistribute safe mass toward its base and check vault attitude as well as roll."""
import numpy as np

import sheave as world
from pathlib import Path
scene=world.scene
def sample(item, output_dir: Path):
    v,right,h,dx,mu,low,ballast,reinforce=item
    x=.33-.50*(v-3.8)
    xml=scene().replace('pos=".33 .2',f'pos="{x} .2').replace('5.93 13.4 .135',f'{right} 13.4 {h/2}').replace('.15 5 .135',f'.15 5 {h/2}')
    xml=xml.replace('<freejoint name="box"/>',f'<freejoint name="box"/><inertial pos="0 0 -{low}" mass="{ballast}" diaginertia="{.83*ballast} {1.03*ballast} {.97*ballast}"/>')
    for j,t in enumerate([-1.6,3.9]):
        y=11.
        xml=xml.replace(f'pos="{t} 11 .81"',f'pos="{t+dx} {y} .81"')
    original_scene, original_output = world.scene, world.E
    world.scene = lambda: xml
    world.E = output_dir
    try:
        r = world.run(0, v, mu, save=True, reinforce=reinforce)
        a = np.genfromtxt(output_dir / "states.csv", delimiter=",", names=True).view(np.recarray)
        tilt=np.degrees(np.arccos(np.clip(1.-2*(a.bi*a.bi+a.bj*a.bj),-1,1)))
        return dict(inputs=item,shell_max=round(float(a.shell.max()),4),tilt=round(float(tilt.max()),2),vz=round(float(a.bz.max()),2),stretch=round(float(max(a.len0.max()-r["rest_lengths"][0],a.len1.max()-r["rest_lengths"][1])),2),**r)
    finally:
        world.scene, world.E = original_scene, original_output
