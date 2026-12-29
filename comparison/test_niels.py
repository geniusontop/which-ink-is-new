import unittest

import cv2
import numpy as np

from comparison import niels


def paint(p, thickness=1):
    mask = np.zeros((128, 128), np.uint8)
    cv2.polylines(mask, [np.array(p, np.int32)], False, 1, thickness)
    return mask.astype(bool)


class NielsTests(unittest.TestCase):
    def test_known_angular_costs(self):
        self.assertAlmostEqual(niels._curvature(np.array([[1, 1], [2, 1], [3, 1]])), 0)
        self.assertGreater(niels._curvature(np.array([[1, 1], [2, 1], [1, 1]])), 0)
        self.assertGreater(niels._curvature(np.array([[1, 1], [1, 2], [2, 2]])), 0)

    def test_crossing_without_hidden_ink(self):
        # One self-loop, two boundary edges. The intended straight-through
        # junction must be selected on first and second visits.
        p = [[10, 10], [80, 80], [80, 10], [10, 80]]
        after = paint(p)
        q, status = niels.niels(after * 0, after, [[8, 8], p[0]], [p[-1]], return_status=True)
        self.assertEqual(status, "ok")
        np.testing.assert_array_equal(q[[0, -1]], np.array(p)[[0, -1]])
        self.assertTrue((q[:, 0] == 80).any())
        self.assertTrue((q[:, 1] == 10).any())
        # Compare the order of the lower and upper parts of the loop.
        self.assertLess(
            np.linalg.norm(q - [75, 75], axis=1).argmin(),
            np.linalg.norm(q - [75, 15], axis=1).argmin(),
        )

    def test_old_ink_is_optional(self):
        before = paint([[60, 4], [60, 123]], 5)
        after = before | paint([[15, 55], [90, 55]])
        q, status = niels.niels(before, after, [[15, 55]], [[90, 55]], return_status=True)
        self.assertEqual(status, "ok")
        np.testing.assert_array_equal(q[:, 0], np.arange(15, 91))
        np.testing.assert_array_equal(q[:, 1], 55.0)

    def test_retraced_branch(self):
        p = [[10, 50], [60, 50], [60, 90], [60, 50], [110, 50]]
        after = paint(p)
        q, status = niels.niels(after * 0, after, [p[0]], [p[-1]], return_status=True)
        self.assertEqual(status, "ok")
        self.assertEqual(np.count_nonzero(q[:, 1] == 75), 2)
        self.assertEqual(np.count_nonzero(q[:, 1] == 90), 1)
        self.assertTrue(after[q[:, 1].astype(int), q[:, 0].astype(int)].all())

    def test_unobservable_and_cap_fallback(self):
        p = [[15, 55], [90, 55]]
        after = paint(p)
        for before, observed, reason in (
            (after, after, "no_visible_skeleton"),
            (after * 0, after, "limit"),
            (after * 0, after | paint([[10, 80], [110, 80]]), "disconnected"),
        ):
            q, status = niels.niels(
                before, observed, [p[0]], [p[1]], max_states=0, return_status=True
            )
            self.assertEqual(status, reason)
            np.testing.assert_array_equal(q, p)


if __name__ == "__main__":
    unittest.main()
