"""Optional checks for the simulation package and its release metrics."""

import importlib
import importlib.util
import pkgutil
import unittest
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from equimodel import simulation


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),
    "Install the simulation extra to test MuJoCo integration",
)
class SimulationTests(unittest.TestCase):
    def test_imports_and_license(self):
        from equimodel.simulation.scene import ASSETS

        for module in pkgutil.iter_modules(simulation.__path__):
            importlib.import_module(f"equimodel.simulation.{module.name}")
        with ZipFile(ASSETS / "panda_collision.zip") as package:
            self.assertIsNone(package.testzip())
            self.assertEqual(package.read("LICENSE"), (ASSETS / "PANDA_LICENSE").read_bytes())

    def test_stationary_support_and_release_window(self):
        from equimodel.simulation.run import score
        from equimodel.simulation.signals import FIELDS

        rows = np.zeros((504, len(FIELDS)))
        rows[:, FIELDS.index("obj_qw")] = 1.0
        rows[:3, FIELDS.index("contact_bits")] = 3
        rows[:2, FIELDS.index("hand_z")] = 9.81
        rows[2:, FIELDS.index("support_z")] = 9.81
        rows[2, FIELDS.index("support_z")] += 0.2
        rows[-1, FIELDS.index("obj_x")] = 0.0004
        station = SimpleNamespace(
            m=SimpleNamespace(body_mass=[1.0]),
            body=0,
            d=SimpleNamespace(warning=[]),
            hull=np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.1]]),
        )
        trace = SimpleNamespace(rows=lambda: rows, st=station, release=3)
        metrics = score(trace, True)
        self.assertTrue(metrics["completed"])
        self.assertAlmostEqual(metrics["impact_N"], 0.2)
        self.assertAlmostEqual(metrics["motion_mm"], 0.4)
        trace.release = 4
        metrics = score(trace, True)
        self.assertFalse(metrics["completed"])
        self.assertIsNone(metrics["motion_mm"])
