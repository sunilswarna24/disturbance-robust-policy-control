"""Unit tests for disturbance scenarios (no robosuite / policy)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_to_torque.disturbance import (
    DisturbRuntime,
    UncertaintyConfig,
    baseline_scenarios,
    combine_forces,
    phase_b_cases,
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

    def test_uncertainty_payload_and_combine(self):
        u = UncertaintyConfig(unmodeled_payload_kg=2.0)
        f = u.payload_force_world()
        self.assertIsNotNone(f)
        self.assertAlmostEqual(float(f[2]), -19.62, places=3)
        tot = combine_forces(f, np.array([10.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(tot, [10.0, 0.0, -19.62]))
        self.assertIsNone(combine_forces(None, None))

    def test_phase_b_cases_cover_all_classes(self):
        names = [c.name for c in phase_b_cases()]
        self.assertIn("clean", names)
        self.assertIn("sustained_drag_45N", names)
        self.assertIn("bump_approach_50N", names)
        self.assertIn("unmodeled_payload_3p5kg", names)
        self.assertIn("joint_friction_10Nm", names)


if __name__ == "__main__":
    unittest.main()
