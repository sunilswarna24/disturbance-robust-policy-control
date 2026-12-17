"""Unit tests for task-space impedance helpers (no robosuite / policy)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_to_torque.task_impedance import (
    TaskImpedanceConfig,
    TaskImpedanceController,
    mat_to_rotvec,
    opspace_matrices,
    rotvec_to_mat,
    scale_osc_action,
)


class TestSO3(unittest.TestCase):
    def test_identity(self):
        R = rotvec_to_mat(np.zeros(3))
        self.assertTrue(np.allclose(R, np.eye(3)))
        self.assertTrue(np.allclose(mat_to_rotvec(np.eye(3)), 0.0))

    def test_roundtrip_small(self):
        w = np.array([0.1, -0.2, 0.05])
        w2 = mat_to_rotvec(rotvec_to_mat(w))
        self.assertTrue(np.allclose(w, w2, atol=1e-8))

    def test_roundtrip_pi(self):
        for axis in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]):
            k = np.asarray(axis, dtype=float)
            k = k / np.linalg.norm(k)
            R = rotvec_to_mat(k * np.pi)
            w = mat_to_rotvec(R)
            self.assertAlmostEqual(float(np.linalg.norm(w)), np.pi, places=5)
            self.assertTrue(np.allclose(rotvec_to_mat(w), R, atol=1e-5))

    def test_orientation_error_sign_matches_cross_formula(self):
        R_curr = rotvec_to_mat(np.array([0.2, -0.1, 0.3]))
        delta = np.array([0.05, -0.04, 0.03])
        R_des = rotvec_to_mat(delta) @ R_curr
        e_log = mat_to_rotvec(R_des @ R_curr.T)
        e_cross = 0.5 * (
            np.cross(R_curr[:, 0], R_des[:, 0])
            + np.cross(R_curr[:, 1], R_des[:, 1])
            + np.cross(R_curr[:, 2], R_des[:, 2])
        )
        self.assertTrue(np.allclose(e_log, delta, atol=1e-8))
        # Small-angle sin(theta) ≈ theta agrees in direction and closely in magnitude
        self.assertTrue(np.allclose(e_log, e_cross, atol=1e-3))


class TestScale(unittest.TestCase):
    def test_full_scale(self):
        dpos, dori, grip = scale_osc_action(np.array([1, -1, 0.5, 1, 0, -1, 0.3]))
        self.assertTrue(np.allclose(dpos, [0.05, -0.05, 0.025]))
        self.assertTrue(np.allclose(dori, [0.5, 0.0, -0.5]))
        self.assertAlmostEqual(grip, 0.3)

    def test_clip_then_scale(self):
        dpos, dori, _ = scale_osc_action(np.array([10.0, 0, 0, -10.0, 0, 0, -1]))
        self.assertTrue(np.allclose(dpos, [0.05, 0, 0]))
        self.assertTrue(np.allclose(dori, [-0.5, 0, 0]))


class TestControllerTarget(unittest.TestCase):
    def test_set_action_relative_to_current_no_windup(self):
        c = TaskImpedanceController()
        p_curr = np.array([0.1, 0.2, 0.9])
        R_curr = np.eye(3)
        # Calling 50 times with the same stationary hand must NOT wind up p_des
        for _ in range(50):
            c.set_action(np.array([1.0, 0, 0, 0, 0, 0.5, -1.0]), p_curr, R_curr)
        self.assertTrue(np.allclose(c.p_des, [0.15, 0.2, 0.9]))
        w = mat_to_rotvec(c.R_des)
        self.assertAlmostEqual(float(w[2]), 0.25, places=6)

    def test_base_frame_rotation(self):
        c = TaskImpedanceController()
        R_base = rotvec_to_mat(np.array([0.0, 0.0, np.pi / 2.0]))  # +90 deg z
        c.set_action(
            np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]),
            np.zeros(3),
            np.eye(3),
            origin_ori=R_base,
        )
        # +x in base becomes +y in world
        self.assertTrue(np.allclose(c.p_des, [0.0, 0.05, 0.0], atol=1e-8))


class TestOpspaceMath(unittest.TestCase):
    def test_nullspace_dynamically_consistent(self):
        rng = np.random.default_rng(7)
        A = rng.normal(size=(7, 7))
        M = A.T @ A + np.eye(7)
        J = rng.normal(size=(6, 7))
        lambda_full, lambda_pos, lambda_ori, N = opspace_matrices(M, J)
        self.assertEqual(lambda_full.shape, (6, 6))
        self.assertEqual(lambda_pos.shape, (3, 3))
        self.assertEqual(lambda_ori.shape, (3, 3))
        # Dynamic consistency: J M^-1 N^T = 0 (nullspace torques cause zero EE accel)
        leak = J @ np.linalg.inv(M) @ N.T
        self.assertTrue(np.allclose(leak, 0.0, atol=1e-8))

    def test_default_critical_damping(self):
        cfg = TaskImpedanceConfig(kp_pos=150.0, kp_ori=150.0, damping_ratio=1.0)
        kd_p, kd_r = cfg.resolved_kd()
        self.assertAlmostEqual(kd_p, 2.0 * np.sqrt(150.0), places=6)
        self.assertAlmostEqual(kd_r, 2.0 * np.sqrt(150.0), places=6)


if __name__ == "__main__":
    unittest.main()
