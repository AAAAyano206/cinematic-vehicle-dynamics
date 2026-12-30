"""Change eye position only, with smooth onset and return to reference endpoints."""
from coupled_camera import project as reference
import numpy as np
import sys
def project(i,path):
    eye,V,K=reference(i,path)
    offset={'crane30':[0,0,5.4],'rear30':[-9,0,2.3],'nose30':[4,0,1.8],'road30':[0,0,-1.9],'arc30':[-4,0,4.7],'dive30':[-4,0,4.7]}[sys.argv[1]]
    t=i/120
    if sys.argv[1] in ("arc30","dive30"):
        v=np.clip((t-.97)/1.48,0,1);v=v*v*(3-2*v)
        offset=[-4*(1-v),0,4.7-(6.6 if sys.argv[1]=="arc30" else 8.3)*v]
    a=min(1,max(0,t/.84),max(0,(4-t)/.85))
    center=np.r_[path[i],0.]
    # Recover original look-at point from the known lateral tracking distance.
    u=np.clip((t-.78)/1.75,0,1);u=u*u*(3-2*u)
    late=np.clip((t-1.75)/1.15,0,1);late=late*late*(3-2*late)
    center+=np.array([0.,-.7*late,.72+.38*u-.28*late])
    eye=eye+np.array(offset)*a*a*(3-2*a)
    f=center-eye;f/=np.linalg.norm(f)
    right=np.cross(f,[0,0,1]);right/=np.linalg.norm(right)
    V[:3,:3]=np.stack([right,-np.cross(right,f),f])
    V[:3,3]=-V[:3,:3]@eye
    return eye,V,K
