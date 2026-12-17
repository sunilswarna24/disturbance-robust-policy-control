"""Unit tests for disturbance scenarios (no robosuite / policy)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from act_controls.disturbance import (
    DisturbRuntime,
    baseline_scenarios,
    scale_scenario,
)


class TestDisturbance(unittest.TestCase):
    def test_catalog_has_none_and_phases(self):
        names = {s.name for s in baseline_scenarios()}
        self.assertIn("none", names)
        self.assertIn("bump_lift", names)
        self.assertIn("impulse", names)

    def test_scale_preserves_direction(self):
        sc = next(s for s in baseline_scenarios() if s.name == "bump_lift")
        scaled = scale_scenario(sc, 40.0)
        f = np.asarray(scaled.force_N)
        self.assertAlmostEqual(np.linalg.norm(f), 40.0, places=5)
        self.assertLess(f[2], 0)

    def test_timed_fires_once(self):
        sc = next(s for s in baseline_scenarios() if s.name == "impulse")
        sc = scale_scenario(sc, 20.0)
        rt = DisturbRuntime(sc, timed_start=5)
        obs = {
            "cube_pos": np.array([0.0, 0.0, 0.83]),
            "robot0_eef_pos": np.zeros(3),
            "robot0_gripper_qpos": np.array([0.02, -0.02]),
            "gripper_to_cube_pos": np.array([0.1, 0.0, 0.1]),
            "object-state": np.zeros(10),
        }
        rt.on_reset(obs)
        self.assertIsNone(rt.force_at(0, obs))
        f1 = rt.force_at(5, obs)
        self.assertIsNotNone(f1)
        # duration_steps=2 → one more active step then clear
        f2 = rt.force_at(6, obs)
        self.assertIsNotNone(f2)
        self.assertIsNone(rt.force_at(7, obs))


if __name__ == "__main__":
    unittest.main()
