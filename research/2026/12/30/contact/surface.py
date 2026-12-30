"""Shared 96x5 wheel support. Distances in metres, solver convention FL FR RL RR."""
import numpy as np
from cinematic_vehicle_dynamics import tread,rollover

def geometry(facets=2):
    curb=rollover.Curb()
    n,b=tread.planes(curb,rollover.curb_geometry(curb))
    if facets>1:
        pairs=((0,4),(1,4),(2,4),(3,4),(0,2),(0,3),(1,2),(1,3))
        n=np.vstack([n,[n[i]*a+n[j]*(facets-a) for i,j in pairs for a in range(1,facets)]])
        n/=np.linalg.norm(n,axis=1,keepdims=True)
        b=(rollover.curb_vertices(curb)@n.T).max(0)
    return tread.ring(),n,b

def contacts(mounted,M,center):
    # Same wheel, supporting plane and sign convention as bottom() and the
    # max-of-minima contact test. Independently verify support on all strips.
    ring,n,b=geometry()
    hub=mounted@M.T+center
    tire=ring@M.T+hub[:,None]
    depth=(tire@n.T-b).min(1)
    face=depth.argmax(1)
    return tire,n[face],b[face],depth.max(1),hub

def elastic(t,X,cloud,ids,M,plane):
    # Unilateral deformation of the rubber shell along the active solver
    # normal. The metal core stays rigid. Report exhausted travel, never
    # reposition a carrier, alter the car pose or retime an impact.
    _,normal,b,gap,hub=plane
    axis=X(M[:,1])
    disp=cloud-X(hub)[ids]
    width=disp@axis
    rad=t.linalg.vector_norm(disp-width[:,None]*axis,dim=1)
    compliant=(rad>.205)|(width.abs()>.083)
    cap=t.where(compliant,t.full_like(rad,.117),t.zeros_like(rad))
    n=X(normal)[ids]
    support=X(b)[ids]
    active=X(gap)[ids]<0
    out=cloud
    for _ in range(4):
        obj=t.relu(support-(out*n).sum(1))*active
        out=out+obj[:,None]*n
        out=out+t.relu(-out[:,2,None])*X([0,0,1])
    delta=out-cloud
    return cloud+delta*t.clamp(cap/t.linalg.vector_norm(delta,dim=1).clamp_min(1e-9),max=1)[:,None]
