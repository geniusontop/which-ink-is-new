import unittest
import numpy as np
from examples import draw, uniform
from fast_seed import coverage
from baselines import baselines
from method import persistence, predict
from stress.render import observations, translate, varying_ink, CONDITIONS


class Visibility(unittest.TestCase):
    def setUp(self):
        self.left = np.array([[32.0, 55.0], [35.0, 55.0], [38.0, 55.0]])
        self.right = np.array([[110.0, 55.0], [113.0, 55.0], [116.0, 55.0]])
        self.b = draw([np.array([[12.0, 22.0], [12.0, 55.0], [38.0, 55.0]])], 3, 8) >= 128
        self.gap = draw([np.array([self.left[-1], self.right[0]])], 3, 8) >= 128
        self.a = self.b | self.gap

    def test_translation_and_border(self):
        for dx, dy in [(-2, 0), (1, 2), (0, -3), (3, 1)]:
            before = translate(self.b, dx, dy)
            b, a = persistence(before, self.a, self.left)
            self.assertFalse((a & ~b & self.b).any())
            self.assertTrue((a & ~b)[55, 80])
            self.assertFalse((b & ~a).any())

    def test_edge_speckle(self):
        a = self.a.copy()
        a[30, 14] = True
        b, a = persistence(self.b, a, self.left)
        self.assertFalse((a & ~b)[30, 14])
        self.assertTrue((a & ~b)[55, 82])

    def test_broken_line(self):
        a = self.a.copy()
        a[:, 65:81] = False
        self.assertIsNone(coverage(self.b, a, self.left, self.right))
        p = predict(self.b, a, self.left, self.right)
        truth = uniform(np.array([self.left[-1], self.right[0]]), 101)
        self.assertLess(np.linalg.norm(uniform(p, 101) - truth, axis=1).mean(), 0.5)
        np.testing.assert_array_equal(p[[0, -1]], truth[[0, -1]])

    def test_graph_initialization(self):
        q = coverage(self.b, self.a, self.left, self.right)
        ref = baselines(self.b, self.a, self.left, self.right)["coverage"]
        np.testing.assert_allclose(q, ref)

    def test_fixed_width(self):
        path = np.array([[25.0, 33.0], [43.0, 72.0], [84.0, 33.0]])
        for base in [6, 8, 10]:
            mask = varying_ink([(path, np.full(3, 0.45))], base)
            np.testing.assert_array_equal(mask, draw([path], 3, base) >= 128)

    def test_observation_contract(self):
        x = np.linspace(0.1, 0.95, 70)
        strokes = [np.column_stack([x, np.sin(2 * x), x])]
        batch = list(observations(2, 2, strokes, True))
        self.assertEqual(tuple(e[0] for e in batch), CONDITIONS)
        for _, (b, a, left, right), truth, _ in batch:
            np.testing.assert_array_equal(batch[0][2], truth)
            self.assertEqual((b.shape, a.shape), ((128, 128), (128, 128)))
            self.assertEqual((left.shape, right.shape), ((3, 2), (3, 2)))
        for k in (1, 2, 4, 5):
            np.testing.assert_array_equal(batch[k][1][2], batch[1][1][2])
        np.testing.assert_array_equal(batch[-1][1][3], batch[3][1][3])
        self.assertTrue(np.any(batch[2][1][1] != batch[1][1][1]))
        self.assertTrue(np.any(batch[5][1][1] != batch[1][1][1]))

    def test_retrace_component_reaches_visible_core(self):
        old = np.zeros((128, 128), bool)
        old[46:49, 12:77] = True
        later = old.copy()
        later[49, 25:80] = True
        later[50:56, 79] = True
        later[49, 14] = True
        b, a = persistence(old, later, self.left)
        delta = a & ~b
        self.assertTrue(delta[49, 25:80].all())
        self.assertFalse(delta[49, 14])

    def test_old_ink_explained_by_tied_translation(self):
        # Both translations of the short bar can explain the ambiguous edge.
        old = np.zeros((128, 128), bool)
        old[51:55, 20:35] = True
        later = np.zeros_like(old)
        later[53:57, 20:39] = True
        later[90:94, 60:100] = True
        b, a = persistence(old, later, self.left)
        self.assertFalse((a & ~b)[53:57, 20:39].any())
        self.assertTrue((a & ~b)[90:94, 60:100].all())
