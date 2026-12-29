import unittest
import numpy as np
from scipy.optimize import check_grad

from examples import example, uniform, draw
from recover import energy, constraints, native
from method import predict, engine


def fixture():
    x = np.linspace(0, 1, 101)
    return example((0, 7, [np.column_stack([x, np.sin(x * 5) * 0.3])]))


class Checks(unittest.TestCase):
    def test_gradient(self):
        inputs, _ = fixture()
        a, b, left, right = inputs
        obs = constraints(a, b)[::12].copy()
        q = uniform(np.vstack((left[-1], right[0])), 7)
        z = np.r_[q[1:-1].ravel() + np.random.default_rng(97).normal(size=10), 2.77]
        for width in (True, False):

            def f(x):
                return energy(x, q[0], q[-1], np.array([[1.0, 1.0], [2.0, -0.4]]), obs, 8, width)

            relative = check_grad(
                lambda x: f(x)[0], lambda x: f(x)[1], z, epsilon=1e-6
            ) / np.linalg.norm(f(z)[1])
            self.assertLess(relative, 2e-5)

    def test_banded_solver_matches_reference_energy(self):
        (a, b, left, right), trace = fixture()
        obs = constraints(a, b)
        q = np.ascontiguousarray(uniform(trace, 20))
        fixed = q[[0, -1]].copy()
        directions = np.array([left[-1] - left[-2], right[1] - right[0]])
        for use_radius in [True, False]:
            p = q.copy()
            r = np.array([2.6])

            def reference():
                return energy(
                    np.r_[p[1:-1].ravel(), r], p[0], p[-1], directions, obs, 4.0, use_radius
                )[0]

            initial = reference()
            value = engine.optimize(
                p, len(p), obs, len(obs), r, directions, 4.0, int(use_radius), 7
            )
            self.assertLessEqual(value, initial + 1e-9)
            self.assertAlmostEqual(reference(), value, places=8)
            np.testing.assert_array_equal(p[[0, -1]], fixed)

    def test_inequality_directions(self):
        q = np.array([[0.0, 0.0], [8.0, 0.0]])

        def value(y, sign):
            obs = np.array([[3.0, y, sign, 1.0]])
            return native.evaluate(q, 2, obs, 1, 2.0, np.zeros_like(q), np.zeros(1))

        self.assertEqual(value(1.0, 1), 0.0)
        self.assertGreater(value(3.0, 1), 0.0)
        self.assertEqual(value(3.0, -1), 0.0)
        self.assertGreater(value(1.0, -1), 0.0)
        self.assertEqual(value(2.0, 0), 0.0)

    def test_unobserved_loop_orientation(self):
        loop = np.array([[60, 40], [24, 70], [70, 90], [60, 40]])
        self.assertTrue(np.array_equal(draw([loop], 4, 10), draw([loop[::-1]], 4, 10)))

    def test_inference_contract(self):
        ins, trace = fixture()
        result = predict(*ins)
        self.assertEqual(ins[0].shape, (128, 128))
        np.testing.assert_allclose(result[[0, -1]], (ins[2][-1], ins[3][0]))
        self.assertLess(
            np.mean(np.linalg.norm(uniform(trace, 101) - uniform(result, 101), axis=1)), 2.0
        )
        self.assertTrue(np.array_equal(predict(*ins), result))


if __name__ == "__main__":
    unittest.main()
