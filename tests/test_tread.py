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
