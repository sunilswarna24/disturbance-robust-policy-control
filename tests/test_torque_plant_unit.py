"""Unit tests for torque plant accessories (no robosuite required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from act_controls.torque_plant import (
    OSCDeltaTarget,
    clip_tau,
    pack_torque_action,
    pd_torques,
)


class TestTorquePlant(unittest.TestCase):
    def test_osc_delta_clips(self):
        t = OSCDeltaTarget(pos=np.zeros(3), axis_angle=np.zeros(3))
        t.apply_delta(np.array([1.0, 0, 0, 2.0, 0, 0, -1.0]))
        self.assertAlmostEqual(t.pos[0], 0.05)
        self.assertAlmostEqual(t.axis_angle[0], 0.5)

    def test_pack_and_clip(self):
        a = pack_torque_action(np.ones(7) * 10.0, grip=-1.0)
        self.assertEqual(a.shape, (8,))
        self.assertEqual(a[-1], -1.0)
        self.assertTrue(np.all(clip_tau(np.array([100.0, -100.0]), 40.0) == [40.0, -40.0]))

    def test_pd_sign(self):
        tau = pd_torques(
            q=np.zeros(7),
            qd=np.zeros(7),
            q_des=np.ones(7),
        )
        self.assertTrue(np.all(tau > 0))


if __name__ == "__main__":
    unittest.main()
