"""Finite-width tire for the BA46 rollover experiment. SI, FL FR RL RR."""
import numpy as np

AXLE = np.array([1.47, 1.47, -1.28, -1.28])
SIDE = np.array([1., -1., 1., -1.])
RADIUS = .322
HALF = .106
HUB = np.column_stack((AXLE, .775*SIDE, np.full(4, -.25)))


def ring(angles=96, strips=5):
    angle = np.arange(angles) * (2*np.pi/angles)
    a, w = np.meshgrid(angle, np.linspace(-1, 1, strips), indexing='ij')
    radius = RADIUS - .009 * w**4
    return np.stack((radius * np.cos(a), HALF*w, radius*np.sin(a)), -1).reshape(-1,3)


def planes(curb, coordinates):
    origin, normal, tangent = coordinates
    h = np.r_[normal[:2], 0.]
    h /= np.linalg.norm(h)
    up = np.array([0., 0., 1.])
    normals = np.array([normal, -h, tangent, -tangent, up, -up])
    offsets = normals @ origin + [0., curb.depth, curb.along, curb.along, curb.height, 0.]
    return normals, offsets


class Envelope:
    """One resultant per tire, from the deepest layer of the undeformed tread."""
    def __init__(self, curb, coordinates, scale=1., angles=96, patch=False, yield_n=0., series=False):
        self.split = series == "split"
        self.edge = series == "edge"
        self.series = series
        self.max_step = 0.
        self.offset = np.zeros((4,3))
        self.yield_n = yield_n
        self.set = np.zeros((4,3))
        self.travel = np.zeros(4)
        self.patch = patch
        self.shape = ring(angles)
        self.curb = curb
        self.scale = scale
        if curb:
            self.normals, self.offsets = planes(curb, coordinates)
            self.origin = coordinates[0]
            if self.edge:
                from .rollover import curb_vertices
                # Add supporting planes through the upper leading and trailing
                # edges. Otherwise a tire can be projected against the wrong
                # side and the net force can flip by 90 degrees in one step.
                edges = []
                for j in (0,1):
                    for x in np.arange(1, 12)/12:
                        n = x*self.normals[j] + (1.-x)*self.normals[4]
                        edges.append(n/np.linalg.norm(n))
                self.normals = np.vstack([self.normals, edges])
                self.offsets = (curb_vertices(curb) @ self.normals.T).max(0)

    def supports(self, pos, R):
        self.R = R
        hubs = (HUB+self.set) @ R.T
        ring_world = self.shape @ R.T
        # Average the equally low strips on level road.
        z = ring_world[:, 2]
        low = ring_world[z <= z.min() + .00005].mean(0)
        road = hubs + low
        contact = hubs.copy()
        self.patch_gap = np.ones(4)
        self.face = np.zeros(4, dtype=int)
        if self.curb is not None:
            local = (pos - self.origin) + hubs
            active = np.flatnonzero((np.abs(local) < [1.75, 1.75, .85]).all(1))
            if len(active):
                vals = (hubs[active,None,:]+pos) @ self.normals.T - self.offsets
                planes_at_points = vals + ring_world @ self.normals.T
                if self.patch:
                    # Whole convex tread support against each curb plane. No spurious
                    # attraction to the bottom/back when tread sinks into a bevel.
                    gaps = planes_at_points.min(1)
                    face = gaps.argmax(1)
                    self.face[active] = face
                    self.patch_gap[active] = gaps.max(1)
                    support = planes_at_points[np.arange(len(active)), :, face]
                    weights = np.maximum(.001 - (support - support.min(1,keepdims=True)), 0.)
                    contact[active] += (weights @ ring_world)/weights.sum(1,keepdims=True)
                else:
                    contact[active] += ring_world[planes_at_points.max(-1).argmin(1)]
        return road, contact

    def reaction(self, points, velocities):
        dist = points @ self.normals.T - self.offsets
        ix = dist.argmax(1)
        gap = dist[np.arange(4), ix]
        if self.patch:
            ix, gap = self.face, self.patch_gap
        direction = self.normals[ix]
        rate = (direction*velocities).sum(-1)
        depth = np.maximum(-gap, 0.)
        k = self.scale*self.curb.stiffness
        if self.split:
            # Side strike. Resolve compliance along the impact direction into
            # an elastic casing in series with a crushable wheel carrier.
            # This is a massless, rate-independent reduction. With a coaxial
            # spring the change of lever arm does not change moment about CG.
            nh = direction @ self.R
            elastic = np.minimum(depth * self.scale / 1.55, .078)
            stroke = depth - elastic
            target = nh*np.minimum(stroke, .235)[:,None]
            if self.max_step:
                # Bounded extension/compression of the carrier. This reduced
                # lag enters body moment but has no independent unsprung mass.
                delta = target-self.offset
                ratio = np.minimum(1., self.max_step / np.maximum(1e-9, np.linalg.norm(delta,axis=1)))
                self.offset += delta*ratio[:,None]
            else:
                self.offset[:] = target
            gap += np.minimum(stroke, .235)
            depth = elastic
            k = 1.55*self.curb.stiffness
        elif self.edge:
            # Closed-form split of equivalent spring compression. Stop after
            # 155 mm of arm travel. No permanent offset on this branch.
            nh = direction @ self.R
            stroke = np.minimum(depth*(1.-self.scale/1.55), .155)
            self.offset[:] = nh*stroke[:,None]
            gap += stroke
            depth -= stroke
            k = 1.55*self.curb.stiffness
        elif self.series:
            # Series solution of radial casing and compliant upright. Both see
            # the same normal force. At a stop the casing takes the remainder.
            # The coefficient supplied here is the *combined* tangent stiffness.
            # The lever change along the normal adds no external torque.
            nh = direction @ self.R
            stroke = np.minimum(depth * (1.-self.scale/1.55), .235)
            elastic = np.minimum(stroke, .13)
            plastic = np.maximum(stroke-elastic,0.)
            self.offset[:] = self.set + nh*stroke[:, None]
            self.set += nh*plastic[:, None]
            self.travel += plastic
            gap = gap + stroke
            depth = depth - stroke
            k = 1.55*self.curb.stiffness
        elif self.yield_n and (depth > 0).any():
            # Series elastic tire + yielding suspension mount. Return the
            # permanent travel along the current compressive normal, in body space.
            hardening = 160000.
            excess = k*depth - self.yield_n - hardening*self.travel
            plastic = np.clip(excess/(k+hardening), 0., .215-self.travel)
            self.travel += plastic
            self.set += (direction @ self.R)*plastic[:,None]
            depth -= plastic
            gap += plastic
        load = k*depth - self.curb.damping*rate
        return np.where(depth > 0, np.maximum(0, load), 0.), direction, gap
