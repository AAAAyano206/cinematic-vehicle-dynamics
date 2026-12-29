"""Tests for the replay diagnostic, independent of the scanned vehicle data."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from cinematic_vehicle_dynamics import rollover as rig

file = Path(__file__).resolve().parents[1] / 'research/2026/12/29/wheel_gap.py'
spec = importlib.util.spec_from_file_location("wheel_gap", file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Wheels(unittest.TestCase):
    def test_plane_sign_and_translation(self):
        curb = rig.Curb()
        origin, _, tangent = rig.curb_geometry(curb)
        inside = origin + np.array([tangent[1], -tangent[0], 0.]) * .31
        inside[2] = .18
        points = np.array([inside, inside + 2 * tangent, inside + [0, 0, .3]])
        row = np.zeros(15)
        row[14] = -rig.CG
        outside = row.copy()
        outside[14] += 1.
        a, b = module.distances([row, outside], points, curb)
        self.assertLess(a[0], 0)
        self.assertTrue((a[1:] > 0).all() and (b > 0).all())

    def test_missing_tread_and_wrong_axles(self):
        for bad in (np.zeros((4, 20, 3)), np.zeros((4, 1440, 3))):
            with self.assertRaises(ValueError):
                module.audit(None, bad)
