import unittest

import numpy as np

from equimodel import fit_response, solve


class Ablations(unittest.TestCase):
    @staticmethod
    def run_variant(name):
        def measure(command):
            return command, 0.002 * (command - np.array([2.0, -1.0]))

        return solve(measure, lambda _: True, [0.01, 0.01], 0.03, 0.0001, 0.0005, variant=name)

    def test_geometry_only_keeps_start(self):
        command, info = self.run_variant("no_contact_model")
        np.testing.assert_array_equal(command, [0, 0])
        self.assertEqual(info["joint_evaluations"], 1)

    def test_single_update_uses_one_bounded_correction(self):
        command, info = self.run_variant("one_shot")
        self.assertEqual(info["joint_evaluations"], 6)
        np.testing.assert_allclose(command, [2 / np.sqrt(5), -1 / np.sqrt(5)])

    def test_independent_axes_refit_without_cross_term(self):
        x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 2.0]])
        g = x @ np.array([[0.002, 0.001], [0.001, 0.003]])
        fit = fit_response(x, g, x[0], coupled=False)
        self.assertEqual(fit.curvature[0, 1], 0.0)
        self.assertEqual(fit.curvature[1, 0], 0.0)
        self.assertGreater(fit.residual, 0.0)
        _, info = self.run_variant("diagonal_response")
        self.assertEqual(info["status"], "joint_restoring_root")

    def test_unknown_variant_fails_before_motion(self):
        with self.assertRaises(ValueError):
            self.run_variant("invalid")
