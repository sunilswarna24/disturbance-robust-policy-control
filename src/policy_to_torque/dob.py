"""Generalized Momentum Disturbance Observer (DOB) for joint-torque control.

Estimates external and unmodeled joint torques (EE wrenches, payload mismatch,
unmodeled joint friction/damping, contact forces) at the inner control rate
without differentiating joint velocities.

From rigid-body momentum p = M(q) qd:
    dp/dt = dM/dt qd + tau_applied - tau_bias + tau_ext
Integrated in discrete momentum space:
    z_k = z_{k-1} + (tau_applied_{k-1} - tau_bias_{k-1} + r_{k-1}) dt
          + (M_k - M_{k-1}) qd_{k-1}
    r_k = K_O (M_k qd_k - p_0 - z_k)  -->  low-pass filtered tau_ext
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DOBConfig:
    gain: float = 40.0  # observer bandwidth K_O (rad/s); tau_o = 1/K_O = 25 ms
    beta: float = 0.90  # feedforward cancellation fraction in [0, 1)
    max_tau: float = 40.0  # absolute cap on compensation torque (N·m)
    act_frac: float = 0.65  # max fraction of each joint's physical actuator range


class MomentumDOB:
    """Discrete generalized-momentum disturbance observer (De Luca / Haddadin)."""

    def __init__(self, dim: int = 7, cfg: DOBConfig | None = None):
        self.dim = int(dim)
        self.cfg = cfg or DOBConfig()
        self.r = np.zeros(self.dim, dtype=float)
        self._p0 = np.zeros(self.dim, dtype=float)
        self._z = np.zeros(self.dim, dtype=float)
        self._prev_M = np.eye(self.dim, dtype=float)
        self._prev_qd = np.zeros(self.dim, dtype=float)
        self._prev_tau_app = np.zeros(self.dim, dtype=float)
        self._prev_tau_bias = np.zeros(self.dim, dtype=float)
        self._has_prev = False

    def reset(self, M: np.ndarray, qd: np.ndarray) -> None:
        M = np.asarray(M, dtype=float).reshape(self.dim, self.dim)
        qd = np.asarray(qd, dtype=float).reshape(self.dim)
        self._p0 = M @ qd
        self._z[:] = 0.0
        self.r[:] = 0.0
        self._prev_M = M.copy()
        self._prev_qd = qd.copy()
        self._prev_tau_app[:] = 0.0
        self._prev_tau_bias[:] = 0.0
        self._has_prev = False

    def update(self, M: np.ndarray, qd: np.ndarray, dt: float) -> np.ndarray:
        """Advance observer from previous recorded command to current (M, qd)."""
        M = np.asarray(M, dtype=float).reshape(self.dim, self.dim)
        qd = np.asarray(qd, dtype=float).reshape(self.dim)
        if not self._has_prev:
            self._p0 = M @ qd
            self._prev_M = M.copy()
            self._prev_qd = qd.copy()
            return self.r.copy()

        dM_qd = (M - self._prev_M) @ self._prev_qd
        self._z = (
            self._z
            + (self._prev_tau_app - self._prev_tau_bias + self.r) * float(dt)
            + dM_qd
        )
        p = M @ qd
        self.r = float(self.cfg.gain) * (p - self._p0 - self._z)
        return self.r.copy()

    def record_command(
        self,
        tau_applied: np.ndarray,
        tau_bias: np.ndarray,
        M: np.ndarray,
        qd: np.ndarray,
    ) -> None:
        """Record the actual actuator-clipped torque applied over this substep."""
        self._prev_tau_app = np.asarray(tau_applied, dtype=float).reshape(self.dim).copy()
        self._prev_tau_bias = np.asarray(tau_bias, dtype=float).reshape(self.dim).copy()
        self._prev_M = np.asarray(M, dtype=float).reshape(self.dim, self.dim).copy()
        self._prev_qd = np.asarray(qd, dtype=float).reshape(self.dim).copy()
        self._has_prev = True

    def compensation(self, actuator_max: np.ndarray | None = None) -> np.ndarray:
        """Bounded feedforward torque (-beta * clip(r)) that cancels tau_ext."""
        lim = np.full(self.dim, float(self.cfg.max_tau), dtype=float)
        if actuator_max is not None:
            amax = np.abs(np.asarray(actuator_max, dtype=float).reshape(self.dim))
            lim = np.minimum(lim, float(self.cfg.act_frac) * amax)
        return -float(self.cfg.beta) * np.clip(self.r, -lim, lim)
