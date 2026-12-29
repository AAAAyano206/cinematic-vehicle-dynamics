import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cinematic_vehicle_dynamics import Config, impact, simulate
from cinematic_vehicle_dynamics import rollover as roll
from cinematic_vehicle_dynamics.rear import rear_impact


class ConstitutiveTests(unittest.TestCase):
    def test_branch_memory_at_unload_and_reload(self):
        branch = impact.DOOR[0]
        force, prior, work = branch.response(0.12, 0.0)
        self.assertGreater(min(force, prior, work), 0.0)
        self.assertEqual(branch.response(0.0, prior), (0.0, prior, 0.0))
        self.assertEqual(branch.response(0.005, prior), (0.0, prior, 0.0))
        self.assertGreater(branch.response(0.14, prior)[1], prior)

    def test_friction_passivity_and_limit(self):
        v = np.array([[3.0, -7.0], [0.01, 0.01], [0.0, 0.0]])
        load = np.array([100.0, 700.0, 400.0])
        f = roll.friction(v, load, 0.2)
        self.assertTrue(np.all((v * f).sum(axis=1) <= 0))
        self.assertTrue(np.all(np.linalg.norm(f, axis=1) <= load * 0.2 + 1e-10))

    def test_rotation_is_proper(self):
        r = roll.rotation(0.4, 0.05, -3.10)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(r), 1.0)

    def test_invalid_parameters(self):
        for params in [
            dict(roof_mu=-0.2),
            dict(roof_damping=float("nan")),
            dict(substeps=0),
            dict(curb="1"),
        ]:
            with self.assertRaises(ValueError):
                Config(**params)


class RolloverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = simulate()

    def test_event_order_and_roll(self):
        m = self.result.metrics
        self.assertLess(m["first_car_load_s"], m["first_curb_load_s"])
        self.assertLess(m["first_curb_load_s"], m["first_roof_load_s"])
        self.assertAlmostEqual(m["final_roll_deg"], -180.0, delta=3.0)
        self.assertGreater(m["last_0_7_s_minimum_roof_load_n"], 0.0)
        self.assertGreater(m["minimum_component_margin_m"], 0.1)
        self.assertAlmostEqual(m["last_0_7_s_travel_m"], 13.64, delta=0.1)

    def test_no_early_crush_or_spontaneous_growth(self):
        d = self.result.damage
        self.assertTrue(np.all(d[d[:, 0] < 0.87, 1:8] == 0.0))
        self.assertTrue(np.all(np.ptp(d[d[:, 0] > 1.08, 1:8], axis=0) == 0.0))
        self.assertGreater(d[-1, 5], 0.02)
        self.assertTrue(np.all(np.diff(d[:, 12:16], axis=0) >= 0.0))
        self.assertTrue(np.all(d[d[:, 0] < 2.4, 12:16] == 0.0))
        np.testing.assert_allclose(d[:, 16:].sum(axis=1), d[:, 9], atol=1e-8)
        self.assertGreater(d[-1, 14], d[-1, 15])
        self.assertGreater(d[-1, 15], 0.0)
        self.assertTrue(np.all(d[-1, 12:14] == 0.0))

    def test_impulse_pair(self):
        (hit,) = self.result.impacts
        np.testing.assert_allclose(
            np.add(hit["impulse_on_a_world_ns"], hit["impulse_on_b_world_ns"]), 0.0, atol=1e-8
        )
        self.assertLess(hit["linear_momentum_residual_ns"], 1e-5)
        self.assertLess(max(hit["angular_impulse_residual_nms"]), 1e-5)
        self.assertGreater(hit["kinetic_energy_dissipated_j"], 0.0)

    def test_no_curb_counterfactual(self):
        control = simulate(Config(curb=False))
        np.testing.assert_array_equal(control.a[:1848], self.result.a[:1848])
        self.assertIsNone(control.metrics["first_roof_load_s"])
        self.assertIsNone(control.metrics["first_curb_load_s"])
        self.assertLess(abs(control.metrics["final_roll_deg"]), 1.0)
        np.testing.assert_array_equal(control.damage[:, 1:8], self.result.damage[:, 1:8])

    def test_feedback_changes_motion(self):
        control = simulate(Config(elastic_feedback=True))
        self.assertGreater(abs(control.impacts[0]["jn"] - self.result.impacts[0]["jn"]), 100.0)
        self.assertGreater(
            abs(control.metrics["final_roll_deg"] - self.result.metrics["final_roll_deg"]), 15.0
        )

    def test_learner_export_alignment(self):
        from cinematic_vehicle_dynamics.dataset import export

        with tempfile.TemporaryDirectory() as folder:
            export(self.result, folder)
            with (
                np.load(Path(folder) / "states.npz") as state,
                np.load(Path(folder) / "labels.npz") as labels,
            ):
                self.assertEqual(state["xyz"].shape, (480, 2, 3))
                self.assertEqual(labels["delta_xyz"].shape, (472, 2, 3))
                self.assertFalse(state["velocity_valid"][0])
                self.assertTrue(state["velocity_valid"][1:].all())
                np.testing.assert_allclose(
                    labels["delta_xyz"][0], state["xyz"][8] - state["xyz"][0]
                )
                self.assertGreater(labels["future_peak_n"][100, 0], 0.0)
                self.assertEqual(state["load"][100, 0], 0.0)

    def test_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            self.result.save(folder)
            for file, cols in [("a", 19), ("b", 19), ("damage", 20)]:
                rows = np.loadtxt(Path(folder) / (file + ".csv"), delimiter=",", skiprows=1)
                self.assertEqual(rows.shape, (4801, cols))
                np.testing.assert_allclose(rows[:, 0], np.arange(4801) / 1200, atol=1e-9)
            json.loads((Path(folder) / "summary.json").read_text())


class RearImpactTests(unittest.TestCase):
    def test_clip_failure_and_permanent_crush(self):
        _, pulse, d, _, error, _ = rear_impact()
        self.assertLess(error, 1e-6)
        self.assertTrue(np.all(np.diff(d[:, 4]) >= 0))
        self.assertEqual(d[-1, 4], 1.0)
        self.assertAlmostEqual(pulse[-1, 8], 0.128584, delta=0.0002)
        self.assertAlmostEqual(pulse[-1, 9], 0.151953, delta=0.0002)
        self.assertTrue(np.all(np.ptp(pulse[pulse[:, 0] > 2.0, 8:16], axis=0) == 0.0))

    def test_no_contact_no_damage(self):
        _, pulse, d, *_ = rear_impact("off")
        self.assertFalse(np.any(d[:, 1:]))
        self.assertFalse(np.any(pulse[:, 3]))

    def test_mild_loading_retains_two_clips(self):
        _, _, d, *_ = rear_impact(severe=False)
        self.assertEqual(d[-1, 4], 0.5)
