"""Unit tests for torque plant helpers (no robosuite required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_to_torque.torque_plant import (
    clip_tau,
    pack_torque_action,
    pd_torques,
)


class TestTorquePlant(unittest.TestCase):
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
