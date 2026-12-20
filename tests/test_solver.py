import unittest

import numpy as np

from equimodel import fit_response, solve
from examples.replay import replay


class ResponseTests(unittest.TestCase):
    def test_shared_cross_term(self):
        x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        H = np.array([[0.01, -0.004], [-0.004, 0.008]])
        center = np.array([0.2, 0.3])
        b = np.array([0.002, -0.001])
        model = fit_response(x, (x - center) @ H + b, center)
        np.testing.assert_allclose(model.offset, b)
        np.testing.assert_allclose(model.curvature, H)
        self.assertLess(model.curvature_sd, 1e-12)

    def test_unobserved_axis(self):
        x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]])
        self.assertIsNone(fit_response(x, x, x[0]))

    def test_window_discards_old_contact(self):
        x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]] * 3)
        g = x.copy()
        g[:3] += 1e4
        np.testing.assert_allclose(fit_response(x, g, x[0]).curvature, np.eye(2), atol=1e-11)

    def test_rejects_nonfinite_reading(self):
        with self.assertRaises(ValueError):
            solve(
                lambda _: ([0, 0], [np.nan, 0]), lambda _: True, [0.01, 0.01], 0.03, 0.0001, 0.0005
            )


class ControllerTests(unittest.TestCase):
    def test_coupled_response_with_encoder_error(self):
        steps = np.array([0.006, 0.012])
        scale = steps / np.sqrt(np.prod(steps))
        curvature = np.array([[0.006, 0.001], [0.001, 0.003]])
        target = np.array([0.35, -0.4])

        def measure(command):
            achieved = command * 0.92
            return achieved, curvature @ ((achieved - target) * scale)

        command, info = solve(measure, lambda c: np.linalg.norm(c) < 2, steps, 0.03, 0.0001, 0.0005)
        self.assertEqual(info["status"], "joint_restoring_root")
        self.assertLess(np.linalg.norm(0.92 * command - target, ord=1), 0.1)

    def test_zero_moment_at_saddle_is_not_a_restoring_root(self):
        def saddle(x):
            return x, x * np.array([0.002, -0.001])

        _, info = solve(
            saddle, lambda x: np.linalg.norm(x) < 1.2, [0.01, 0.01], 0.03, 0.0001, 0.0005
        )
        self.assertEqual(info["status"], "joint_support_unresolved")

    def test_clearance_precedes_motion(self):
        def forbidden(_):
            self.fail("The solver attempted an infeasible motion")

        cmd, info = solve(forbidden, lambda _: False, [0.01, 0.01], 0.03, 0.0001, 0.0005)
        np.testing.assert_array_equal(cmd, [0, 0])
        self.assertEqual(info["joint_evaluations"], 0)

    def test_contact_loss(self):
        _, info = solve(lambda _: None, lambda _: True, [0.01, 0.01], 0.03, 0.0001, 0.0005)
        self.assertEqual(info["status"], "joint_no_contact")

    def test_flashlight_replay(self):
        replayed = replay()
        self.assertEqual(replayed["observations"], 31)
        self.assertEqual(replayed["status"], "joint_restoring_root")
