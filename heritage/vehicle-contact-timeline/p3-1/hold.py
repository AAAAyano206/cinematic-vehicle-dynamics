"""Braking to rest. Regularise the tire law below 1.0 m/s with a unilateral stop."""
import numpy as np
from pathlib import Path
import generate as g
m=g.Maneuver('brake_hold',11.,((0,0,.18,0,0),(.25,0,1,0,0),(1.3,0,1,0,0),(1.48,0,0,0,0),(1.70,0,0,1,0),(4,0,0,1,0)))
a,_=g.simulate(m)
i=np.where(a[:,4]<1.)[0][0]
for j in range(i,len(a)):
 p=a[j-1];t=a[j,0]-a[i-1,0]
 a[j,4]=max(0,p[4]-8.7/g.HZ)
 ds=(a[j,4]+p[4])*.5/g.HZ
 a[j,1]=p[1]+ds
 a[j,8:12]=p[8:12]+ds/g.RADIUS*(1-.41*a[j,4])
 q=max(0,t-a[i-1,4]/8.7)
 decay=np.exp(-8.97*q)*(np.cos(7.19*q)+1.2476*np.sin(7.19*q))
 a[j,12:15]=a[i-1,12:15]*decay
 a[j,15:]=g.STATIC_LOAD+(a[i-1,15:]-g.STATIC_LOAD)*np.exp(-q*21)
assert (np.diff(a[:,8:12],axis=0)>=0).all() and np.ptp(a[-500:,1])==0
print(a[:,4].max()*3.6,a[-1,1],a[a[:,4]==0][0,0],a[:,12].min()*180/np.pi)
np.savetxt(Path(__file__).with_name('hold.csv'),a,fmt='%.9f',delimiter=',',header=g.HEADER,comments='')
