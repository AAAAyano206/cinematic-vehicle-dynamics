"""Contact-gated pane state, transport of irregular shard polygons, SI."""
import numpy as np, cv2 as cv
def basis(a):
 c,s=np.cos(a),np.sin(a)
 return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rotations(w,t):
 n=np.linalg.norm(w,axis=1)
 u=w/np.maximum(n[:,None],1.e-9)
 r=np.cross(np.eye(3)[None],u[:,None,:])
 ang=(t*n)[:,None,None]
 return np.eye(3)+np.sin(ang)*r+(1-np.cos(ang))*(r@r)
class Window:
 def __init__(self,path,view,states,car,mode):
    self.start=None
    if states is None or view not in [2,3] or 'safe' in mode:return
    # Sensitivity study only. No measured material threshold is claimed.
    self.limit=.029 if 'fragile' not in mode else .019
    valid=np.flatnonzero((states[:,3]>=self.limit)&(states[:,6]>0)&(states[:,7]>0))
    if not len(valid):return
    self.start=float(states[valid[0],0]);g=np.load(path)
    self.label=g['label'];self.release=g['release'];self.crack=g['crack']
    self.edge=(self.label!=np.roll(self.label,1,axis=0))|(self.label!=np.roll(self.label,1,axis=1))
    self.centers=g['centers']
    self.glint=np.random.default_rng(71).uniform(.52,.92,len(self.release))
    # Source coordinates follow the visible left rear quarter glass boundary.
    self.corners=np.float32([[996,470],[1089,479],[1130,543],[1012,558]] if view==2 else [[867,489],[999,501],[1062,573],[860,578]])
    self.map=cv.getPerspectiveTransform(self.corners,np.float32([[0,0],[511,0],[511,255],[0,255]]))
    self.verts=g['verts'][:,:,[0,1,0]].copy()
    self.verts[:,:,2]=self.verts[:,:,0];self.verts[:,:,0]=-.38*self.verts[:,:,1]
    self.spin=g['spin'][:,[1,2,0]]
    self.at=self.start+self.release.astype(float)
    u,z=self.centers.T
    self.outside=g['velocity'][:,1]>0
    # Hand-off includes translation and angular velocity at release, not just the ejecta speed.
    rows=np.stack([np.interp(self.at,car[:,0],q) for q in car.T],1)
    _,X,Y,yaw,v,beta,rate=rows[:,:7].T
    lateral=.778-.41*z
    run=-.661+.82*u+.19*z
    loc=np.stack([lateral,1.158+.81*z,run],1)
    c=np.cos(yaw);s=np.sin(yaw)
    self.rot=np.stack([basis(a) for a in yaw])
    self.p0=(self.rot@loc[:,:,None])[:,:,0]+np.stack([Y,Y*0,X],axis=1)
    vel=g['velocity'][:,[1,2,0]].copy()
    vel[:,0]+=beta+rate*run
    vel[:,2]+=v-rate*lateral
    self.v0=(self.rot@vel[:,:,None])[:,:,0]
 def skin(self,i,gpu,img,tex,rgb,U,V):
    dt=i/120.-self.start
    if dt<0:return rgb
    if not hasattr(self,'texture'):
        self.texture=img(np.stack((self.crack[self.label],self.release[self.label],self.edge,self.glint[self.label]),axis=2).astype('f'))
    u,v,q=[a*U+b*V+c for a,b,c in self.map.tolist()]
    u=u/q;v=v/q
    mask=((u>=0)&(v>=0)&(u<511)&(v<255))
    # Nearest sampling prevents retained cells from bleeding across a shared boundary.
    crack,release,edge,glint=tex(self.texture,u.round(),v.round())
    opening=(dt>=release)&mask
    damaged=(dt>=crack)&mask&~opening
    reflected=rgb*(.67+.34*glint)+glint*25+edge*27
    # Dark interior return and a less reflective seat silhouette survive after release.
    cabin=rgb*.27+gpu([10,8,6])[:,None,None]
    frame=((u<9)|(v<7)|(u>503)|(v>244))
    cabin=cabin+frame*glint*(8+edge*20)
    cabin=cabin+((v-165)/100).clamp(-.45,.21)*6

    return rgb*(~(opening|damaged))+reflected*damaged+cabin*opening
 def draw(self,i,P,origin,out,a0,a1,z0,z1,gpu,torch):
    if self.start is None:return {}
    raw=i/120.-self.at
    state=dict(trigger=self.start,cracked=int((i/120.-self.start>=self.crack).sum()),free=int((raw>=0).sum()),visible=0)
    keep=(raw>=0)&self.outside&(raw<1.2)
    if not keep.any():return state
    elapsed=raw[keep]
    # Ballistic trajectory with linear drag. Stop at first road contact.
    k=.93
    age=elapsed[:,None];inv=-np.expm1(-k*age)/k
    p=self.p0[keep]+self.v0[keep]*inv
    p[:,1]-=(9.81/k)*(age-inv)[:,0]
    R=self.rot[keep]@rotations(self.spin[keep],elapsed)
    points=self.verts[keep]@R.transpose(0,2,1)+p[:,None,:]
    uvz=(points-[origin[1],0,origin[0]])@P[:,:3].T+P[:,3]
    center=uvz.mean(1)
    px=center[:,:2]/center[:,2:3]
    within=(points[:,:,1].min(1)>.001)&(center[:,2]>.5)&(px[:,0]>-10)&(px[:,1]>-10)&(px[:,0]<1290)&(px[:,1]<730)
    if not within.any():return state
    screen=uvz[within,:,:2]/uvz[within,:,2:]
    selected=center[within]
    xx0,yy0=np.maximum(0,np.floor(screen.min((0,1)))-2).astype(int)
    xx1,yy1=np.minimum([1280,720],np.ceil(screen.max((0,1)))+2).astype(int)
    if xx1<=xx0 or yy1<=yy0:return state
    canvas=np.zeros((yy1-yy0,xx1-xx0,3),np.float32)
    normal=R[within,:,0]
    sparkle=np.abs(normal@np.array([.62,.74,-.26]))
    for j in np.argsort(-selected[:,2]):
        color=49+80*abs(normal[j,1])+153*sparkle[j]**16
        poly=np.int32((screen[j]-[xx0,yy0])*16)
        cv.fillConvexPoly(canvas,poly,(float(selected[j,2]),float(color),float(.15+.58*sparkle[j]**4)),shift=4)
        if sparkle[j]>.71:cv.line(canvas,poly[0],poly[2],(float(selected[j,2]),float(min(color+77,242)),.6),1,shift=4)
    depth,lum,matte=gpu(canvas).permute(2,0,1)
    sy=slice(yy0,yy1);sx=slice(xx0,xx1)
    matte=matte*(1-a0[sy,sx]*(z0[sy,sx]<depth))*(1-a1[sy,sx]*(z1[sy,sx]<depth))
    region=out[:,sy,sx];region.copy_(torch.lerp(region,lum*gpu([1.05,1.,.94])[:,None,None],matte))
    state['visible']=float(matte.sum())
    return state
