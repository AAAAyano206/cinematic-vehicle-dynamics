#!/usr/bin/env python3
"""Recompute the archived gradient, metrics, and candidate state offline."""

import argparse
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from calibrate import ROOT, SOURCE, SUBSTEPS, finite_difference, metrics, read, simulate

EVIDENCE = ROOT / "evidence"
OUTPUT = ROOT / "outputs"


def columns(table, names):
    return np.column_stack([table[name] for name in names])


def read_trace(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def read_json(path):
    return json.loads(path.read_text())


def assert_metrics(actual, expected):
    for name, value in expected.items():
        np.testing.assert_allclose(actual[name], value, atol=1e-7, rtol=1e-7)


class CalibrationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = read()
        cls.trace = read_trace(SUBSTEPS)

    def test_load_trace(self):
        capture = read_json(EVIDENCE / "substep-capture.json")
        np.testing.assert_array_equal(self.trace["step"], np.arange(5760))
        np.testing.assert_allclose(self.trace["time_s"], np.arange(5760) / 1440)
        force = columns(self.trace, [f"f{i}_N" for i in range(4)])
        self.assertTrue(np.isfinite(force).all())
        self.assertTrue((force >= 0).all())
        self.assertEqual(np.count_nonzero(force), capture["nonzero_step_pillars"])
        first, last = np.flatnonzero(force.sum(axis=1))[[0, -1]]
        self.assertEqual((first, last), (capture["first_active_step"], capture["last_active_step"]))
        np.testing.assert_allclose(force.max(axis=0), capture["max_instantaneous_N"])
        np.testing.assert_allclose(
            force.reshape(480, 12, 4).mean(axis=1).max(axis=0), capture["mean_of_substeps_N"]
        )
        self.assertTrue(capture["source_replay_matches_parent_summary"])

    def test_gradients_metrics_and_exported_state(self):
        target_p = torch.tensor(columns(self.state, [f"p{i}" for i in range(4)]))
        baseline_d = columns(self.state, [f"d{i}" for i in range(4)])
        target_d = torch.tensor(np.maximum(baseline_d, 0))
        ticks = torch.arange(480)
        initial = torch.tensor([-0.9555, -0.8473, -1.0986, -1.2164], dtype=torch.float64)

        for rate in (120, 1440):
            with self.subTest(rate=rate):
                report = read_json(EVIDENCE / f"calibration-{rate}.json")
                cache = read_trace(EVIDENCE / f"roof-state-{rate}.csv")
                if rate == 1440:
                    force = torch.tensor(columns(self.trace, [f"f{i}_N" for i in range(4)]))
                    force = force.reshape(480, 12, 4)
                else:
                    force = torch.tensor(columns(self.state, [f"n{i}" for i in range(4)]))
                active = torch.sum(force, dim=tuple(range(1, force.ndim))) > 500
                train = active & (ticks % 2 == 0)
                holdout = active & (ticks % 2 == 1)
                self.assertEqual(int(train.sum()), report["split"]["train_active_even_ticks"])
                self.assertEqual(int(holdout.sum()), report["split"]["holdout_active_odd_ticks"])

                analytic, numeric = finite_difference(initial, force, target_p, target_d, train)
                relative_error = np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric)
                self.assertLess(relative_error, 1e-6)
                np.testing.assert_allclose(analytic, report["gradient_check"]["analytic"], rtol=1e-7)
                assert_metrics(
                    metrics(initial, force, target_p, target_d, holdout),
                    report["baseline"]["holdout"],
                )

                parameters = report["parameters"]
                fraction = torch.tensor([
                    (parameters["stiffness_N_per_m"] - 0.6e6) / 1.8e6,
                    (parameters["yield_N"] - 8e3) / 30e3,
                    (parameters["hardening_N_per_m"] - 40e3) / 180e3,
                    parameters["flow_rate"] / 0.35,
                ], dtype=torch.float64)
                raw = torch.logit(fraction)
                p, d = simulate(raw, force)
                assert_metrics(
                    metrics(raw, force, target_p, target_d, holdout),
                    report["autograd"]["holdout"],
                )
                self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), report["source"]["sha256"])
                np.testing.assert_array_equal(cache["tick"], np.arange(480))
                np.testing.assert_array_equal(cache["door_m"], self.state.door)
                self.assertEqual(np.ptp(cache["door_m"][120:]), 0)
                np.testing.assert_allclose(columns(cache, [f"p{i}_m" for i in range(4)]), p.numpy(), atol=1e-12)
                np.testing.assert_allclose(columns(cache, [f"d{i}_m" for i in range(4)]), d.numpy(), atol=1e-12)
                np.testing.assert_allclose(cache["delta_mean_m"], (d.numpy() - baseline_d).mean(axis=1), atol=1e-12)

    def test_higher_rate_candidate_retains_negative_result(self):
        low = read_json(EVIDENCE / "calibration-120.json")
        high = read_json(EVIDENCE / "calibration-1440.json")
        self.assertLess(
            low["autograd"]["holdout"]["total_rmse_mm"],
            high["autograd"]["holdout"]["total_rmse_mm"],
        )
        self.assertAlmostEqual(
            high["autograd"]["holdout"]["total_rmse_mm"],
            high["coordinate_search"]["holdout"]["total_rmse_mm"],
            delta=0.1,
        )


def check_reproduced(output_dir):
    for rate in (120, 1440):
        expected = read_json(EVIDENCE / f"calibration-{rate}.json")
        report = read_json(output_dir / f"calibration-{rate}.json")
        assert report["optimization_budget"] == {"adam_steps": 900, "search_trials": 300}
        for method in ("baseline", "autograd", "coordinate_search"):
            for split in ("train", "holdout"):
                assert_metrics(report[method][split], expected[method][split])
        expected_state = np.loadtxt(EVIDENCE / f"roof-state-{rate}.csv", delimiter=",", skiprows=1)
        state = np.loadtxt(output_dir / f"roof-state-{rate}.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(state, expected_state, atol=1e-8, rtol=1e-7)
    expected_trace = np.loadtxt(SUBSTEPS, delimiter=",", skiprows=1)
    replay_trace = np.loadtxt(output_dir / "roof-loads-1440.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(replay_trace, expected_trace, atol=1e-7, rtol=1e-7)
    print("Replayed contact trace and both full optimizations match the archive.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reproduced", type=Path, metavar="OUTPUT_DIR")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CalibrationChecks)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.reproduced:
        check_reproduced(args.reproduced)
