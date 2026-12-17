"""Model-based joint torque from bridged references."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import mujoco
import numpy as np


class ControllerMode(str, Enum):
    PD = "pd"
    GCOMP_PD = "gcomp_pd"
    ID_PD = "id_pd"


@dataclass(frozen=True)
class ControllerGains:
    kp: float = 80.0
    kd: float = 8.0


class ModelBasedController:
    """PD residual with optional gravity compensation or full inverse dynamics.

    Modes
    -----
    pd       : τ = Kp e + Kd ė
    gcomp_pd : τ = g(q) + Kp e + Kd ė
    id_pd    : τ = M q̈* + C q̇ + g + Kp e + Kd ė   (via ``mj_inverse``)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        mode: ControllerMode = ControllerMode.ID_PD,
        gains: ControllerGains | None = None,
    ):
        self.model = model
        self.data = data
        self.mode = mode
        self.gains = gains or ControllerGains()
        self.nv = model.nv

    def torque(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        qdd_des: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tau_cmd, tau_fb)`` where ``tau_fb`` is the PD residual only."""
        e = q_des - q
        ed = qd_des - qd
        tau_fb = self.gains.kp * e + self.gains.kd * ed

        if self.mode == ControllerMode.PD:
            return tau_fb.copy(), tau_fb

        # Write state for MuJoCo dynamics queries.
        self.data.qpos[: self.nv] = q
        self.data.qvel[: self.nv] = qd
        self.data.qacc[: self.nv] = 0.0
        mujoco.mj_forward(self.model, self.data)

        if self.mode == ControllerMode.GCOMP_PD:
            # Bias forces with zero velocity ≈ gravity for this model family.
            self.data.qvel[: self.nv] = 0.0
            mujoco.mj_forward(self.model, self.data)
            tau_ff = self.data.qfrc_bias[: self.nv].copy()
            self.data.qvel[: self.nv] = qd
            return tau_ff + tau_fb, tau_fb

        # Full inverse dynamics at desired acceleration.
        self.data.qacc[: self.nv] = qdd_des
        mujoco.mj_inverse(self.model, self.data)
        tau_ff = self.data.qfrc_inverse[: self.nv].copy()
        return tau_ff + tau_fb, tau_fb
