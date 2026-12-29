"""Synthetic, download-free tests for temporary links and shortcut proposals."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

import bridge_fit as bridge
from examples import length
from method import predict as original


def crossing(broken):
    """A horizontal stroke over an earlier U-shaped line."""
    left = np.array([[18., 45.], [21., 45.], [24., 45.]])
    right = np.array([[104., 45.], [107., 45.], [110., 45.]])
    before = np.zeros((128, 128), bool)
    before[44:47, 8:25] = True
    before[45:96, 48:51] = before[45:96, 78:81] = True
    before[93:96, 48:81] = True
    after = before.copy()
    after[44:47, 24:105] = True
    if broken:
        after[44:47, 56:73] = False
    return before, after, left, right


def double_back():
    knots = ([(x, 30) for x in range(20, 59, 2)] +
             [(x, 30) for x in range(56, 33, -2)] +
             [(34, y) for y in range(32, 77, 2)] +
             [(x, 76) for x in range(36, 76, 2)])
    path = np.array(knots, dtype=float)
    additions = path[(path[:, 1] == 30) | (path[:, 1] >= 54)]
    blank = np.ones((128, 128), np.uint8)
    blank[tuple(additions[:, ::-1].astype(int).T)] = 0
    return path, additions, cv2.distanceTransform(blank, cv2.DIST_L2, 5)


class TemporaryLinks(unittest.TestCase):
    def test_intact_crossing_preserves_original(self):
        obs = crossing(False)
        with patch.object(bridge, "reconstruct", wraps=bridge.reconstruct) as fits:
            result = bridge.predict(*obs)
        self.assertEqual(fits.call_count, 1)
        np.testing.assert_array_equal(result, original(*obs))
        self.assertLess(np.max(np.abs(result[:, 1] - 45)), 0.1)

    def test_link_is_only_a_proposal(self):
        before, after, left, right = crossing(True)
        mask = bridge.link_mask(before, after, left, right)
        self.assertTrue(mask[45, 64])
        self.assertFalse(after[45, 64])
        self.assertFalse(mask[94, 64])
        self.assertTrue(mask[after & ~before].all())
        self.assertEqual(cv2.connectedComponents(mask.astype(np.uint8))[0], 2)
        with patch.object(bridge, "reconstruct", wraps=bridge.reconstruct) as fits:
            base, linked, result = bridge.stages(before, after, left, right)
        self.assertGreaterEqual(fits.call_count, 2)
        for call in fits.call_args_list:
            np.testing.assert_array_equal(call.args[1], before)
            np.testing.assert_array_equal(call.args[2], after)
        self.assertLess(length(linked), length(base) - 50)
        self.assertLess(np.max(np.abs(result[:, 1] - 45)), 1.5)

    def test_read_only_inputs_and_fractional_endpoints(self):
        obs = crossing(True)
        obs[2][:] += [0.25, -0.25]
        obs[3][:] += [-0.25, 0.25]
        saved = tuple(x.copy() for x in obs)
        for x in obs:
            x.flags.writeable = False
        paths = bridge.stages(*obs)
        for p in paths:
            self.assertTrue(np.isfinite(p).all())
            np.testing.assert_array_equal(p[[0, -1]], [obs[2][-1], obs[3][0]])
        np.testing.assert_array_equal(paths[-1], bridge.predict(*obs))
        for x, ref in zip(obs, saved):
            np.testing.assert_array_equal(x, ref)

    def test_no_new_ink(self):
        _, after, left, right = crossing(False)
        obs = (after, after.copy(), left, right)
        np.testing.assert_array_equal(bridge.predict(*obs), original(*obs))

    def test_component_limit(self):
        _, _, left, right = crossing(False)
        after = np.zeros((128, 128), bool)
        after[2:32:4, 2:32:4] = True
        self.assertIsNone(bridge.link_mask(np.zeros_like(after), after, left, right))


class Shortcuts(unittest.TestCase):
    def test_proposals_retain_support_at_every_new_pixel(self):
        path, additions, clearance = double_back()
        # An existing fitting residual may exceed the absolute tolerance.
        additions = np.vstack((additions, [26., 24.]))
        proposals = list(bridge.shortcuts(path, additions, clearance))
        self.assertGreater(len(proposals), 0)
        self.assertLessEqual(len(proposals), 3)
        for proposal in proposals:
            self.assertLess(length(proposal), length(path))
            np.testing.assert_array_equal(proposal[[0, -1]], path[[0, -1]])
            # Independently check retained knots, without credit for the new chord.
            for pixel in additions:
                old = np.linalg.norm(path - pixel, axis=1).min()
                new = np.linalg.norm(proposal - pixel, axis=1).min()
                self.assertLessEqual(new, max(3.4, old + 0.75) + 1e-12)

    def test_clearance_and_unique_support_are_both_required(self):
        path, additions, clearance = double_back()
        self.assertTrue(list(bridge.shortcuts(path, additions, clearance)))
        # Preserve one input at a time to isolate the two rejection rules.
        self.assertFalse(list(bridge.shortcuts(path, additions, np.zeros_like(clearance))))
        self.assertFalse(list(bridge.shortcuts(path, path.copy(), clearance)))


if __name__ == "__main__":
    unittest.main()
