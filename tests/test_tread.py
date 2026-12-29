import unittest
import numpy as np
from cinematic_vehicle_dynamics import Config, simulate
from cinematic_vehicle_dynamics import rollover as r
from cinematic_vehicle_dynamics.tread import HUB, ring, Envelope
from cinematic_vehicle_dynamics.footprint import tread_world, rubber


class TreadTests(unittest.TestCase):
    def test_default_compatible(self):
        self.assertEqual(Config().tread_scale, 0.)
        with self.assertRaises(ValueError):
            Config(tread_scale=float('nan'))

    def test_support_is_render_surface(self):
        body = Envelope(None, None)
        for roll in np.linspace(-3.2, .3, 22):
            row = np.array([40., 0., 0., .1, -.2, roll])
            road, _ = body.supports(row[:3], r.rotation(*row[3:]))
            truth = tread_world(row, False)
            np.testing.assert_allclose(road[:, 2] + r.CG, truth[:, :, 2].min(1), atol=.00005)

    def test_ground_and_free(self):
        row = np.zeros(6)
        tire = tread_world(row)
        self.assertLess(abs(tire[:, :, 2].min()), 1.e-8)
        row[2] = 1
        np.testing.assert_allclose(tread_world(row), tread_world(row, False))
        np.testing.assert_allclose(rubber(HUB, HUB, np.array([0., 1, 0])), HUB)

    def test_passive_unload_and_separation(self):
        curb = r.Curb()
        env = Envelope(curb, r.curb_geometry(curb), patch=True)
        env.supports(np.zeros(3), np.eye(3))
        loads, _, _ = env.reaction(HUB, np.zeros_like(HUB))
        self.assertEqual(loads.sum(), 0)
        env.patch_gap[:] = -.003
        loads, _, _ = env.reaction(HUB, np.tile(20*env.normals[0], (4,1)))
        self.assertEqual(loads.sum(), 0)

    def test_invalid_combinations(self):
        for kw in [dict(series=True),dict(mount_speed=4.),dict(block_mass_kg=1000.),
                   dict(edge=True),dict(split=True),dict(tread_scale=float("inf"))]:
            with self.assertRaises(ValueError):
                Config(**kw)

    def test_split_travel_and_rate(self):
        curb=r.Curb()
        env=Envelope(curb,r.curb_geometry(curb),scale=.248,patch=True,series="split")
        env.max_step=12./4800.
        env.supports(np.zeros(3),np.eye(3))
        env.patch_gap[:]=-.23
        force,_,_=env.reaction(HUB,np.zeros_like(HUB))
        self.assertTrue((force>0).all())
        self.assertLessEqual(np.linalg.norm(env.offset,axis=1).max(),env.max_step+1e-10)
        env.patch_gap[:]=1.
        force,_,_=env.reaction(HUB,np.zeros_like(HUB))
        self.assertFalse(force.any())
        np.testing.assert_allclose(env.offset,0.,atol=1e-10)

    def test_surface_moves_with_mount(self):
        offset=np.zeros((4,3))
        offset[1]=[.05,.02,.1]
        a=tread_world(np.zeros(6),False)
        b=tread_world(np.zeros(6),False,offset)
        np.testing.assert_allclose(b-a,np.broadcast_to(offset[:,None],a.shape),atol=1e-10)

    def test_actual_motion_enters_reaction(self):
        from cinematic_vehicle_dynamics.upright import Upright
        curb = r.Curb()
        for limit in (3., 12.):
            env = Upright(curb, r.curb_geometry(curb), scale=.248, patch=True, dt=1./4800, limit=limit)
            env.supports(np.zeros(3),np.eye(3))
            env.patch_gap[:] = -.052
            force, n, gap = env.reaction(HUB, -5*env.normals[0]+0*HUB)
            rate = -5+(env.relative*n).sum(-1)
            expected = np.maximum(0., -env.k*(gap+rate/4800.)-curb.damping*rate)
            np.testing.assert_allclose(force, expected)
            self.assertLessEqual(np.linalg.norm(env.offset,axis=1).max(),limit/4800.+1.e-10)
            if limit == 3.:
                restricted = force
            else:
                self.assertTrue((force < restricted).all())
