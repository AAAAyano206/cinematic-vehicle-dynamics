"""Focused CPU tests. Pass --proof PATH to render a synthetic contact sheet."""

import sys
import unittest

import cv2 as cv
import numpy as np

from scatter import Scatter


VELOCITY = np.array([14.0, 0.0, 0.0])
CONTACT = np.array([0.0, 0.0, 0.0])
P = np.array([[960.0, 0.0, -640.0, 6400.0],
              [0.0, -960.0, -470.0, 4700.0],
              [0.0, 0.0, -1.0, 10.0]])


def frame():
    return np.full((720, 1280, 3), (31, 35, 40), dtype=np.uint8)


def render(scatter, index, contact=None, velocity=VELOCITY, load=0.0, glass=None, camera=P):
    plate = frame()
    scatter.draw(plate, camera, index, contact, velocity, load, glass)
    return plate


class ScatterTests(unittest.TestCase):
    def test_sparks_require_loaded_sliding_road_contact(self):
        for contact, velocity, load in (
            (None, VELOCITY, 18000),
            (CONTACT, VELOCITY, 0),
            (CONTACT, VELOCITY, -100),
            (CONTACT, [0, -16, 0], 18000),
            ([0, 0.22, 0], VELOCITY, 18000),
        ):
            with self.subTest(contact=contact, velocity=velocity, load=load):
                effect = Scatter()
                for index in range(16):
                    output = render(effect, index, contact, velocity, load)
                    np.testing.assert_array_equal(output, frame())
                self.assertFalse(effect._sparks)

    def test_birth_tracks_contact_and_load_and_velocity_set_intensity(self):
        low, high, slow, reverse = (Scatter() for _ in range(4))
        origin = np.array([1.25, 0., 0.38])
        output = render(high, 0, origin, VELOCITY, 24000)
        self.assertTrue(high._sparks)
        for spark in high._sparks:
            np.testing.assert_array_equal(spark.position, origin)
            self.assertGreater(spark.velocity[0], 0.0)
            self.assertLessEqual(spark.velocity[1], 0.72)

        homogeneous = P @ np.r_[origin, 1]
        u, v = (homogeneous[:2] / homogeneous[2]).round().astype(int)
        changed = np.any(output != frame(), axis=2)
        self.assertTrue(changed[v - 1:v + 2, u - 1:u + 2].any())
        self.assertLessEqual(int(changed.sum()), 9)
        self.assertEqual(output.dtype, np.uint8)

        render(low, 0, origin, VELOCITY, 2000)
        render(slow, 0, origin, [3, 0, 0], 24000)
        self.assertGreater(len(high._sparks), len(low._sparks))
        self.assertGreater(len(high._sparks), len(slow._sparks))
        render(reverse, 0, origin, -VELOCITY, 24000)
        self.assertTrue(all(spark.velocity[0] < 0 for spark in reverse._sparks))

    def test_sparks_detach_stay_low_and_expire_without_emitter(self):
        effect = Scatter()
        render(effect, 0, CONTACT, load=18000)
        spark = effect._sparks[0]
        heights = [spark.position[1]]
        for index in range(1, spark.lifetime):
            render(effect, index, [23.0, 0.0, 5.0], [-50, 0, 3])
            heights.append(spark.position[1])
        self.assertGreater(spark.position[0], 0.15)
        self.assertTrue(all(p.born == 0 for p in effect._sparks))
        self.assertGreaterEqual(min(heights), 0.0)
        self.assertLess(max(heights), 0.035)
        np.testing.assert_array_equal(render(effect, 19), frame())

    def test_glass_releases_once_bounces_twice_and_keeps_world_state(self):
        effect = Scatter()
        release = np.array([[0.0, 0.94, 0.0]])
        render(effect, 4, velocity=[8, 0, 0], glass=release)
        shard = effect._shards[0]
        np.testing.assert_array_equal(shard.position, release[0])
        render(effect, 4, velocity=[80, 0, 0], glass=release)
        self.assertEqual(len(effect._shards), 1)

        rebound_frames = []
        last_rebounds = 0
        for index in range(5, 165):
            previous_lateral_speed = np.linalg.norm(shard.velocity[[0, 2]])
            render(effect, index, velocity=[-40, 0, 0])
            self.assertGreaterEqual(shard.position[1], 0.0)
            if shard.rebounds != last_rebounds:
                rebound_frames.append(index)
                self.assertGreater(shard.velocity[1], 0.0)
                self.assertLess(np.linalg.norm(shard.velocity[[0, 2]]), previous_lateral_speed)
                last_rebounds = shard.rebounds
        self.assertEqual(len(rebound_frames), 2, rebound_frames)
        self.assertTrue(shard.settled)
        self.assertGreater(shard.position[0], 2.0)
        self.assertEqual(shard.position[1], 0.0)
        np.testing.assert_array_equal(render(effect, 173), frame())

    def test_camera_reprojects_same_state_and_clips_behind_camera(self):
        effect = Scatter()
        plate = render(effect, 20, CONTACT, load=18000)
        shift = 37
        shifted = P.copy()
        shifted[0] += shift * shifted[2]
        positions = [p.position.copy() for p in effect._sparks]
        second = render(effect, 20, camera=shifted)
        np.testing.assert_array_equal(np.roll(plate, shift, axis=1), second)
        for previous, spark in zip(positions, effect._sparks):
            np.testing.assert_array_equal(previous, spark.position)
        behind = P.copy()
        behind[2, 3] = -1.0
        np.testing.assert_array_equal(render(effect, 20, camera=behind), frame())
        with self.assertRaises(ValueError):
            render(effect, 19)

    def test_skips_expire_particles_and_seed_repeats_pixels(self):
        left, right = Scatter(29), Scatter(29)
        for index in (0, 1, 8, 77, 94, 101):
            args = (index, CONTACT, VELOCITY, 12000, [[-0.2, 0.8, 0.2]] if index == 1 else None)
            np.testing.assert_array_equal(render(left, *args), render(right, *args))
        np.testing.assert_array_equal(render(left, 1000000), frame())
        self.assertFalse(left._shards or left._sparks)


def _proof(path):
    effect = Scatter()
    seed = np.random.default_rng(13)
    release = seed.uniform([-0.18, 0.79, -0.24], [0.28, 0.98, 0.24], (14, 3))
    captures = {}
    wanted = (7, 16, 25, 47, 70, 95)
    for index in range(max(wanted) + 1):
        plate = frame()
        plate[470:] = (45, 48, 51)
        for y in (471, 489, 528, 593):
            cv.line(plate, (0, y), (1279, y), (48, 51, 54), 1)
        point = [-0.63 + (index - 8) * 8.0 / 120, 0.0, 0.0] if 8 <= index < 27 else None
        effect.draw(plate, P, index, point, [8, 0, 0], 21000 if point is not None else 0,
                    release if index == 16 else None)
        if index in wanted:
            tile = plate[350:529, 540:1170].copy()
            cv.putText(tile, f'F{index:03}', (15, 26), cv.FONT_HERSHEY_SIMPLEX,
                       0.49, (204, 209, 215), 1, cv.LINE_AA)
            captures[index] = tile
    tiles = list(captures.values())
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    if not cv.imwrite(path, sheet):
        raise OSError(f'Cannot write diagnostic image to {path}')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--proof':
        _proof(sys.argv[2])
    else:
        unittest.main()
