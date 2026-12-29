"""Focused tests and optional contact-sheet render for the P7 underside."""
import argparse
from itertools import product
import math
import time
import unittest

import cv2 as cv
import numpy as np

import belly


def camera(eye, target=(0, 0.23, 0), focal=980, principal=(640, 360)):
    eye = np.array(eye, dtype=float)
    look = np.asarray(target, dtype=float) - eye
    look /= np.linalg.norm(look)
    right = np.array([0., 0., 1.]) - look * look[2]
    right /= np.linalg.norm(right)
    down = np.cross(look, right)
    rotation = np.array([right, down, look])
    K = np.array([[focal, 0, principal[0]], [0, focal, principal[1]], [0, 0, 1.]])
    return K @ np.column_stack([rotation, -rotation @ eye])


def pixel(P, point):
    uvz = P @ np.r_[point, 1.]
    return tuple(np.rint(uvz[:2]/uvz[2]).astype(int))


def canvas():
    image = np.empty((720, 1280, 3), dtype=np.uint8)
    image[:] = (99, 111, 123)
    return image


class BellyTests(unittest.TestCase):
    def test_closed_at_roof_and_side_angles(self):
        original = canvas()
        for eye in ((6, 3, 1), (0.2, 6, 0.5), (6, belly.SILL_Y + 0.01, 0)):
            frame = original.copy()
            P = camera(eye)
            self.assertIsNone(belly.raster(P, spin=1.2))
            self.assertIsNone(belly.draw(frame, P, spin=1.2))
            np.testing.assert_array_equal(frame, original)

    def test_draw_matches_visible_raster_depth(self):
        P = camera((0.6, -6.6, 1.7))
        x, y, bgr, depth = belly.raster(P, spin=0.24)
        visible = depth > 0
        self.assertGreater(np.count_nonzero(visible), 35_000)
        self.assertTrue(np.isfinite(depth).all())
        self.assertGreater(depth[visible].min(), belly.NEAR)
        self.assertGreater(np.percentile(bgr[visible], 96) - np.percentile(bgr[visible], 10), 37)
        frame = canvas()
        expected = frame.copy()
        expected[y:y+depth.shape[0], x:x+depth.shape[1]][visible] = bgr[visible]
        belly.draw(frame, P, spin=0.24)
        np.testing.assert_array_equal(frame, expected)

    def test_door_and_exterior_wheel_occlude_underside(self):
        original = canvas()
        for sign in (-1, 1):
            P = camera((sign*6.6, -1.37, 1.5))
            frame = original.copy()
            belly.draw(frame, P, 1.2)
            changed = np.any(frame != original, axis=2)
            self.assertGreater(np.count_nonzero(changed), 4_000)
            for height in (0.30, 0.43, 0.63):
                for z in (-1.0, -0.5, 0., 0.5, 1.0):
                    x, y = pixel(P, (sign*0.879, height, z))
                    self.assertFalse(changed[y, x], (sign, height, z))
            for axle in belly.AXLES:
                x, y = pixel(P, (sign*belly.OUTER_X, belly.HUB_Y, axle))
                self.assertFalse(changed[y-3:y+4, x-3:x+4].any())

    def test_far_inner_face_is_visible_while_near_outer_face_is_transparent(self):
        P = camera((3.6, -5.5, 0.2))
        x0, y0, _, depth = belly.raster(P, 0.7)
        for axle in belly.AXLES:
            x, y = pixel(P, (-belly.INNER_X, belly.HUB_Y - 0.214, axle))
            self.assertGreater(depth[y-y0, x-x0], 0)
            x, y = pixel(P, (belly.OUTER_X, belly.HUB_Y, axle))
            self.assertEqual(depth[y-y0, x-x0], 0)

    def test_spin_and_seed_animate_material_without_changing_depth(self):
        P = camera((2.3, -5.7, 1.5))
        _, _, first, depth = belly.raster(P, 0.0, 17)
        _, _, spun, spun_depth = belly.raster(P, 0.21, 17)
        _, _, repeated, _ = belly.raster(P, math.tau, 17)
        _, _, another_seed, seeded_depth = belly.raster(P, 0.0, 18)
        np.testing.assert_array_equal(first, repeated)
        np.testing.assert_array_equal(depth, spun_depth)
        np.testing.assert_array_equal(depth, seeded_depth)
        visible = depth > 0
        self.assertGreater(np.count_nonzero(first[visible] != spun[visible]), 400)
        self.assertGreater(np.count_nonzero(first[visible] != another_seed[visible]), 1_000)

    def test_offscreen_and_behind_camera_are_transparent(self):
        self.assertIsNone(belly.raster(camera((2, -5, 1), principal=(-900, 360)), 0))
        self.assertIsNone(belly.raster(camera((2, -5, 1), target=(4, -10, 2)), 0))

    def test_cropped_close_and_homogeneous_depth_scale(self):
        P = camera((1.15, -0.15, 0.1), focal=530, principal=(300, 360))
        x, y, bgr, depth = belly.raster(P, 0.3)
        xx, yy, bgr_scaled, depth_scaled = belly.raster(P * 3, 0.3)
        self.assertEqual((x, y), (xx, yy))
        np.testing.assert_array_equal(bgr, bgr_scaled)
        np.testing.assert_allclose(depth_scaled, depth*3, atol=2e-5)
        self.assertTrue(np.isfinite(depth).all())
        self.assertGreaterEqual(depth[depth > 0].min(), belly.NEAR - 1e-6)

    def test_near_plane_intersection(self):
        P = camera((0.91, -0.05, 1.9), target=(-0.1, 0.2, 0),
                   focal=530, principal=(300, 360))
        box = np.array(list(product((-0.89, 0.89), (0, 0.89), (-2.26, 2.24))))
        z = box @ P[2, :3] + P[2, 3]
        self.assertLess(z.min(), 0)
        self.assertGreater(z.max(), belly.NEAR)
        _, _, _, depth = belly.raster(P, 0.3)
        self.assertTrue(np.isfinite(depth).all())
        self.assertGreater(np.count_nonzero(depth), 100_000)
        self.assertGreaterEqual(depth[depth > 0].min(), belly.NEAR - 1e-6)


def preview(path):
    rows = []
    for label, eye, phase in [
        ("underfront", (0.6, -6.6, 1.7), 0.24),
        ("front quarter", (2.5, -4.8, 2.7), 0.74),
        ("rear quarter", (-2.5, -4.6, -2.5), 1.04),
        ("near side sill", (6.6, -1.37, 1.5), 1.2),
    ]:
        frame = canvas()
        belly.draw(frame, camera(eye), phase)
        frame = cv.resize(frame, (640, 360), interpolation=cv.INTER_AREA)
        cv.putText(frame, label, (16, 31), cv.FONT_HERSHEY_SIMPLEX, 0.65, (24, 28, 32), 1, cv.LINE_AA)
        rows.append(frame)
    sheet = np.vstack([np.hstack(rows[:2]), np.hstack(rows[2:])])
    if not cv.imwrite(path, sheet):
        raise OSError(f"Could not write preview to {path}")


def benchmark():
    P = camera((0.6, -6.6, 1.7))
    frame = canvas()
    belly.draw(frame, P, 0.0)
    samples = []
    for i in range(24):
        start = time.perf_counter()
        belly.draw(frame, P, i*0.11)
        samples.append((time.perf_counter()-start)*1000)
    return np.percentile(samples, [50, 95])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    if args.preview:
        preview(args.preview)
    if args.benchmark:
        median, p95 = benchmark()
        print(f"720p underside draw, 24 warm frames: median {median:.1f} ms, p95 {p95:.1f} ms")
    raise SystemExit(not result.wasSuccessful())
