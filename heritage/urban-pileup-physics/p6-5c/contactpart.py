"""Thin folded sheet and articulated chine trim, SI units, Y up, Z forward."""
import numpy as np
import cv2 as cv

def spin(a):
 c,s=np.cos(a),np.sin(a)
 return np.array([[1,0,0],[0,c,-s],[0,s,c]])

def basis(yaw):
 c,s=np.cos(yaw),np.sin(yaw)
 return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def trim(rows,structure,pulse,mode):
 # Six rings along a curved extrusion, black ABS flange and a bright return.
 s=np.linspace(0,1,10)[:,None]
 outline=np.array([[.002,.033],[-.046,.022],[-.048,-.035],[.004,-.021],[.010,.017]])
 mesh=np.empty((len(s),len(outline),3))
 mesh[:,:,0]=.917-.115*s**3+outline[:,0]
 mesh[:,:,1]=-.005*s+.033*(s-.41)**2+.017*np.sin(5.1*s)*s+outline[:,1]*(.48+.3*np.sin(3.1416*s))
 mesh[:,:,2]=.476*s
 mesh=mesh.reshape(-1,3)
 faces=[]
 for j in range(len(s)-1):
    for k in range(5):
        a=5*j+k;b=5*j+(k+1)%5
        faces.append(([a,b,b+5,a+5],k))
 faces+=[([*range(5)],2),([*range(45,50)],1)]
 def world(i):
    _,x,y,a=rows[i,:4]
    return np.array([y,0,x]),basis(a)
 frac=structure[:,4]
 if 'weak' in mode:frac=np.maximum.accumulate((np.maximum(0,structure[:,1]-structure[:,2])[:,None]*.24>=np.array([.008,.012,.018,.024])*.465).mean(1))
 if 'weld' in mode:frac=frac*0
 pts=[];released=False
 angle=omega=0.
 for i in range(480):
    t,x0,y0,yaw,v,w,rate=rows[i,:7]
    center,M=world(i)
    step=1/120
    if frac[i]<=0:pts.append(None);continue
    if not released:
        # A torsion spring at the last anchor resists gravity and opening.
        limit=.035+.46*frac[i]
        for j in range(10):
            omega+=((limit-angle)*750-19*omega)/1200
            angle+=omega/1200
        pivot=center+M@np.array([0,.218,1.808])
        local=mesh.copy()
        local[:,0]+=.15*angle+.042*frac[i]
        local[:,1]+=.034*np.sin(2.2*np.pi*local[:,2]/.476+.32)*frac[i]
        local[:,2]*=1.-pulse[i,7]/.535
        R=M@spin(angle)
        xyz=local@R.T+pivot
        if xyz[:,1].min()<0:
            angle-=abs(float(xyz[:,1].min()))/.43;omega=min(0.,omega)
            R=M@spin(angle);xyz=local@R.T+pivot
            xyz[:,1]=np.maximum(xyz[:,1],0.)
        if frac[i]>=1.:
            released=True
            pos=xyz.mean(0);body=(xyz-pos)@R
            vel=M@np.array([w+3.9+rate*2.,.68,v+1.12-rate*.92])
            omega=min(13.,omega+5.8);roll=0.;omega2=7.8
    else:
        for _ in range(6):
            dt=step/6;vel-=dt*(.009*np.linalg.norm(vel)*vel+[0.,9.81,0.]);pos+=vel*dt
            angle+=omega*dt;roll+=omega2*dt
            R=M0@spin(angle)@basis(roll)
            xyz=body@R.T+pos
            m=xyz[:,1].min()
            if m<0:
                pos[1]-=m;xyz[:,1]-=m
                vel[1]=abs(vel[1])*.29;vel[[0,2]]*=.988
                omega=-omega*.38;omega2*=.89
    if not released or frac[i-1]<1.:M0=M.copy()
    # Exterior side guard against both wheels, using the support of their tyre cylinders.
    if released:
        rel=(xyz-center)@M
        for axle in [1.40,-1.40]:
            near=np.hypot(rel[:,2]-axle,rel[:,1]-.335)<.348
            if near.any() and rel[near,0].min()<.964 and rel[near,0].max()>.66:
                corr=.964-rel[near,0].min()
                xyz+=corr*M[:,0];pos+=corr*M[:,0];rel[:,0]+=corr
                vel+=M[:,0]*max(0.,1.3-vel@M[:,0])
    pts.append((xyz,frac[i],released))
 return pts,faces

def raster(part,faces,P,center):
 if part is None:return None
 xyz,fraction,free=part
 proj=(xyz-[center[1],0,center[0]])@P[:,:3].T+P[:,3]
 if proj[:,2].min()<3.6:return None
 uv=proj[:,:2]/proj[:,2:]
 x,y,w,h=cv.boundingRect(uv.astype('f'))
 x0=max(0,x-2);y0=max(0,y-2);x1=min(1280,x+w+2);y1=min(720,y+h+2)
 if x0>=x1 or y0>=y1:return None
 canvas=np.zeros((y1-y0,x1-x0,5),'f')
 cols=np.array([[75,87,111],[27,29,31],[14,15,16],[38,43,48],[69,76,81]])
 for face,k in sorted(faces,key=lambda z:-proj[z[0],2].mean()):
    corners=xyz[face];normal=np.cross(corners[1]-corners[0],corners[2]-corners[0])
    normal/=max(np.linalg.norm(normal),1e-8)
    color=cols[k]*(.58+.43*abs(normal[1])+.26*abs(normal[0]))
    polygon=np.int32((uv[face]-[x0,y0])*16.)
    local=np.zeros(canvas.shape[:2],np.uint8)
    cv.fillConvexPoly(local,polygon,1,shift=4)
    canvas[local!=0]=[*color,1,proj[face,2].mean()]
 return x0,y0,canvas
