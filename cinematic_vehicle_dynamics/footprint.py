"""Surface samples for diagnostics and for the differentiable rasterizer."""
import numpy as np
from .tread import HUB, SIDE, HALF, RADIUS, planes, ring
from .rollover import CG, rotation, Curb, curb_geometry

CURB = Curb()
NORMAL, BOUNDS = planes(CURB, curb_geometry(CURB))
PROFILE = ring()


def pose(row):
    return rotation(*row[3:6]), np.array([row[0], row[1], CG+row[2]])


def rubber(raw, hubs, axle, flex=True):
    """Bounded normal compliance of the tread, not the alloy rim.
    Deliberately leave unsupported deep incursions measurable.
    """
    if not flex:
        return raw
    delta = raw - hubs
    width = delta @ axle
    radius = np.linalg.norm(delta-width[...,None]*axle, axis=-1)
    weight = np.clip((radius-.194)/.104, 0., 1.)
    z = np.maximum(0., -raw[...,2])
    road = np.minimum(z,.069)*weight
    side = np.clip(width / HALF,-1.,1.)
    out = raw + (.22*side*road)[...,None]*axle
    out[...,2] += road
    if np.min(np.abs(out[...,0]-CURB.x)) < 2:
        ds = out @ NORMAL.T - BOUNDS
        face = ds.argmax(axis=-1)
        crush = np.clip(-ds.max(axis=-1),0.,.080)*weight
        out += crush[...,None]*NORMAL[face]
    return out


def tread_world(row, flex=True, mount=0.):
    mat,center=pose(row)
    hubs=(HUB+mount) @ mat.T + center
    return rubber(PROFILE @ mat.T + hubs[:,None],hubs[:,None],mat[:,1],flex)
