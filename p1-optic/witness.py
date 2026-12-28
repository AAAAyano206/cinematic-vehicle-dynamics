"""First intersection of the evaluated Blender scene and calibrated image rays.
A transparent object's first surface does not predict its transmitted radiance.
"""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
def evaluate(dst,scene,cam,camera,tag):
    data=json.load(open('code/'+tag+'.json'))
    for item in scene.objects:
        if item.hide_render:item.hide_viewport=True
    bpy.context.view_layer.update()
    dg=bpy.context.evaluated_depsgraph_get()
    def hit(u,v):
        vec=cam.matrix_world.to_3x3()@Vector(((u+.5-960)*36/1920,(540-v-.5)*36/1920,-cam.data.lens))
        yes,loc,normal,idx,obj,_=scene.ray_cast(dg,cam.location,vec.normalized(),distance=80.)
        if not yes:return ('sky',None)
        return (obj.name,loc)
    rows=[]
    for win in data['windows']:
        camera(win['start']);anchors={}
        for group in win.get('holdout',[]):
            for rec in group['examples']:
                anchors[rec['track']]=hit(*rec['origin'])
        for group in win.get('holdout',[]):
            camera(group['frame']);M=cam.matrix_world.inverted()
            for rec in group['examples']:
                k=rec['track'];obj,pos=anchors[k];dest,point=hit(rec['x'],rec['y'])
                if pos is None:continue
                p=M@pos;f=-cam.data.lens*1920/(36*p.z)
                pix=(959.5+f*p.x,539.5-f*p.y)
                blocker,q=hit(*pix)
                distance=None if q is None else round((pos-q).length*1000,2)
                err=round(math.dist(pix,(rec['x'],rec['y'])),3)
                rows.append(dict(frame=group['frame'],track=k,origin=obj,measured=dest,expected=blocker,depth_gap_mm=distance,static_surface_error_px=err,triangulated_px=round(rec['residual_px'],3),u=round(rec['x'],2),v=round(rec['y'],2)))
    (dst/'witness.json').write_text(json.dumps(rows,indent=1)+'\n')
    print('RAYS',len(rows),flush=True)
