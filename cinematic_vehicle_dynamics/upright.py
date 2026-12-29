"""Implicit, overdamped carrier in series with a unilateral casing, SI."""
import numpy as np
from .tread import Envelope


class Upright(Envelope):
    """Massless mount. One series compliance per wheel, no free energy on release."""
    def __init__(self, *args, dt, limit, **kwargs):
        super().__init__(*args, **kwargs)
        self.dt = dt
        self.limit = limit
        self.k = 1.55*self.curb.stiffness if self.curb else 0.
        self.km = self.k*self.scale/(1.55-self.scale)
        self.cm = 6400.
        self.relative = np.zeros((4,3))

    def supports(self,pos,R):
        self.set[:] = self.offset
        return super().supports(pos,R)

    def reaction(self, points, velocities):
        # The old mount position is already in the finite-volume support.
        # Solve velocities at t + dt. A kinematic limit changes the casing
        # deformation and relative approach rate, not just the visible wheel.
        n = self.normals[self.face]
        axis = n @ self.R
        rate = (velocities*n).sum(-1)
        gap = self.patch_gap.copy()
        tire_damp = self.curb.damping+self.k*self.dt
        mount_damp = self.cm+self.km*self.dt
        free = -self.km*self.offset/mount_damp
        free_rate = (free*axis).sum(-1)
        force = np.maximum(0.,(-self.k*gap-tire_damp*(rate+free_rate))/(1.+tire_damp/mount_damp))
        force[gap >= 0.] = 0.
        v = free + axis*(force/mount_damp)[:,None]
        speed = np.linalg.norm(v,axis=1,keepdims=True)
        v *= np.minimum(1.,self.limit/np.maximum(speed,1.e-12))
        candidate = self.offset+self.dt*v
        candidate *= np.minimum(1.,.155/np.maximum(1.e-12,np.linalg.norm(candidate,axis=1,keepdims=True)))
        self.relative = (candidate-self.offset) / self.dt
        self.offset[:] = candidate
        rel = rate+(self.relative*axis).sum(-1)
        load = np.maximum(0.,-self.k*gap-tire_damp*rel)
        return np.where(gap<0.,load,0.), n, gap
