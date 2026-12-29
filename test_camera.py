"""Synthetic checks of changing ink visibility, independent of video files."""
import unittest

import numpy as np

import camera_fit as camera
from bridge_fit import predict as repair


class CameraFit(unittest.TestCase):
    def setUp(self):
        self.blank = np.zeros((128, 128), bool)
        self.left = np.array([[44., 70.], [47., 70.], [50., 70.]])
        self.right = np.array([[40., 40.], [37., 37.], [34., 34.]])

    def test_visible_endpoints_preserve_repair_even_without_additions(self):
        ink = self.blank.copy()
        ink[70, 50] = ink[40, 40] = True
        obs = ink, ink.copy(), self.left, self.right
        original = repair(*obs)
        for p in (*camera.variants(*obs), camera.predict(*obs)):
            np.testing.assert_array_equal(p, original)

    def test_reappearing_tail_and_detached_ink(self):
        left = np.array([[34., 60.], [37., 60.], [40., 60.]])
        right = left + [60., 0.]
        after = self.blank.copy()
        after[59:62, 10:95] = True  # Includes the previously hidden prefix.
        after[80:100, 70:73] = True
        obs = self.blank, after, left, right
        saved = tuple(x.copy() for x in obs)
        for x in obs:
            x.flags.writeable = False
        filtered, prior, full = camera.variants(*obs)
        np.testing.assert_array_equal(prior, repair(*obs))
        np.testing.assert_array_equal(filtered, full)
        np.testing.assert_array_equal(full, camera.predict(*obs))
        np.testing.assert_allclose(full[:, 1], 60., atol=.1)
        self.assertTrue(np.all(np.diff(full[:, 0]) > 0))
        for x, original in zip(obs, saved):
            np.testing.assert_array_equal(x, original)

    def test_filtering_exposes_sparse_corner(self):
        cap = self.blank.copy()
        cap[69:72, 49:53] = True
        after = cap.copy()
        after[10:18, 90:93] = True  # Far enough to make the raw evidence dense.
        obs = self.blank, after, self.left, self.right
        original = repair(*obs)
        filtered, prior, full = camera.variants(*obs, repaired=original)
        np.testing.assert_array_equal(filtered, repair(self.blank, cap, *obs[2:]))
        np.testing.assert_array_equal(prior, original)
        np.testing.assert_array_equal(full, camera.predict(*obs))
        np.testing.assert_allclose(full, [[50., 70.], [70., 70.], [40., 40.]])

    def test_hidden_quarter_circle(self):
        left = np.array([[24., 30.], [27., 30.], [30., 30.]])
        right = np.array([[60., 60.], [60., 63.], [60., 66.]])
        p = camera.predict(self.blank, self.blank, left, right)
        np.testing.assert_array_equal(p[[0, -1]], [left[-1], right[0]])
        self.assertGreater(len(p), 2)
        np.testing.assert_allclose(np.linalg.norm(p - [30., 60.], axis=1), 30.)
        self.assertTrue(np.all(np.diff(p, axis=0) >= 0))

    def test_stationary_coincident_and_opposed_directions(self):
        still = np.tile([50.25, 70.5], (3, 1))
        for left, right in [(still, still), (still, still + 12),
                            (self.left, self.left[::-1] + [25., 0.])]:
            with self.subTest(end=right[0]):
                p = camera.predict(self.blank, self.blank, left, right)
                self.assertTrue(np.isfinite(p).all())
                np.testing.assert_array_equal(p[[0, -1]], [left[-1], right[0]])


if __name__ == "__main__":
    unittest.main()
