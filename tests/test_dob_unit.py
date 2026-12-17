"""Unit tests for the Generalized Momentum Disturbance Observer (no robosuite)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_to_torque.dob import DOBConfig, MomentumDOB


class TestMomentumDOB(unittest.TestCase):
    def test_zero_residual_on_clean_plant(self):
        dt = 0.002
        M = np.diag([4.0, 3.0, 2.0, 1.5, 1.0, 0.8, 0.5])
        M_inv = np.linalg.inv(M)
        qd = np.zeros(7)
        dob = MomentumDOB(7, DOBConfig(gain=40.0, beta=0.9))
        dob.reset(M, qd)

        for k in range(200):
            tau_bias = np.array([0.0, 15.0, -5.0, 10.0, 0.0, 2.0, 0.0])
            tau_app = tau_bias + np.sin(0.05 * k) * np.ones(7)
            r = dob.update(M, qd, dt)
            self.assertTrue(np.allclose(r, 0.0, atol=1e-10))
            dob.record_command(tau_app, tau_bias, M, qd)
            qdd = M_inv @ (tau_app - tau_bias)
            qd = qd + qdd * dt

    def test_step_disturbance_convergence(self):
        dt = 0.002
        M = np.diag([3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6])
        M_inv = np.linalg.inv(M)
        qd = np.zeros(7)
        tau_ext = np.array([12.0, -18.0, 8.0, -6.0, 4.0, -2.0, 1.5])
        dob = MomentumDOB(7, DOBConfig(gain=40.0, beta=0.9))
        dob.reset(M, qd)

        r = np.zeros(7)
        for _ in range(150):  # 0.30 s = 12 time constants
            tau_bias = np.zeros(7)
            tau_app = -5.0 * qd
            r = dob.update(M, qd, dt)
            dob.record_command(tau_app, tau_bias, M, qd)
            qdd = M_inv @ (tau_app - tau_bias + tau_ext)
            qd = qd + qdd * dt

        self.assertTrue(np.allclose(r, tau_ext, atol=1e-2))

    def test_time_varying_mass_matrix_no_false_residual(self):
        dt = 0.002
        qd = np.array([0.4, -0.3, 0.2, 0.5, -0.2, 0.1, 0.3])
        M0 = np.diag([3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6])
        dob = MomentumDOB(7, DOBConfig(gain=40.0))
        dob.reset(M0, qd)

        M = M0.copy()
        for k in range(100):
            tau_bias = np.zeros(7)
            tau_app = np.zeros(7)
            r = dob.update(M, qd, dt)
            self.assertTrue(np.allclose(r, 0.0, atol=1e-10))
            dob.record_command(tau_app, tau_bias, M, qd)
            # Vary M smoothly with zero acceleration (qdd = 0)
            M = M0 * (1.0 + 0.15 * np.sin(0.03 * (k + 1)))

    def test_compensation_respects_per_joint_actuator_limits(self):
        dob = MomentumDOB(7, DOBConfig(gain=40.0, beta=0.9, max_tau=40.0, act_frac=0.6))
        dob.r = np.full(7, 100.0)
        amax = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0])
        comp = dob.compensation(amax)
        # Joints 0..4 capped at 0.9 * min(40, 48) = 36; joints 5..6 at 0.9 * 7.2 = 6.48
        self.assertTrue(np.allclose(comp[:5], -36.0))
        self.assertTrue(np.allclose(comp[5:], -6.48))

    def test_anti_windup_when_actuator_clips(self):
        dt = 0.002
        M = np.eye(7) * 2.0
        M_inv = np.linalg.inv(M)
        qd = np.zeros(7)
        tau_ext = np.array([20.0, 0, 0, 0, 0, 0, 0], dtype=float)
        dob = MomentumDOB(7, DOBConfig(gain=40.0, beta=0.9, max_tau=10.0))
        dob.reset(M, qd)

        r = np.zeros(7)
        for _ in range(150):
            r = dob.update(M, qd, dt)
            tau_cmd = -10.0 * qd + dob.compensation()
            # Plant clips to +-12 Nm
            tau_app = np.clip(tau_cmd, -12.0, 12.0)
            dob.record_command(tau_app, np.zeros(7), M, qd)
            qd = qd + (M_inv @ (tau_app + tau_ext)) * dt

        # Despite saturation, observer still estimates the true 20 Nm disturbance accurately
        self.assertAlmostEqual(float(r[0]), 20.0, places=1)


if __name__ == "__main__":
    unittest.main()
