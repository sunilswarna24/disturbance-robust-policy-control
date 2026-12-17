"""OSC-delta → EE target → joint τ accessory (no PolicyBridge / gate).

Pain point we unlock before plumbing:
  policy (or demo) emits 7-D OSC deltas; we hold an EE pose target and
  produce joint torques for a JOINT_TORQUE Lift env.

Absent mode: PD on joint error to an IK/holding reference (fair baseline later).
Present mode: gravity / ID-style feedforward + PD (reuses ModelBasedController ideas
on the robosuite q/qd, not arm7.xml).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OSCDeltaTarget:
    """Integrate OSC_POSE-style deltas into an absolute EE pose target."""

    pos: np.ndarray  # (3,)
    axis_angle: np.ndarray  # (3,) orientation residual in axis-angle
    max_pos_step: float = 0.05
    max_ori_step: float = 0.5

    def apply_delta(self, action7: np.ndarray) -> None:
        a = np.asarray(action7, dtype=float).reshape(-1)
        if a.size < 6:
            raise ValueError(f"expected >=6 OSC dims, got {a.size}")
        dpos = np.clip(a[:3], -self.max_pos_step, self.max_pos_step)
        dori = np.clip(a[3:6], -self.max_ori_step, self.max_ori_step)
        self.pos = self.pos + dpos
        self.axis_angle = self.axis_angle + dori


@dataclass
class JointPDGains:
    kp: float = 80.0
    kd: float = 8.0


def gravity_torques(env) -> np.ndarray:
    """Bias / gravity compensation from the live MuJoCo model (Panda arm joints)."""
    from act_controls.franka_lift import joint_indices

    sim = env.sim
    idxs = joint_indices(env)
    # qfrc_bias ≈ Coriolis + gravity for current state
    return np.asarray(sim.data.qfrc_bias[idxs], dtype=float).copy()


def pd_torques(
    q: np.ndarray,
    qd: np.ndarray,
    q_des: np.ndarray,
    qd_des: np.ndarray | None = None,
    gains: JointPDGains | None = None,
) -> np.ndarray:
    g = gains or JointPDGains()
    qd_des = np.zeros_like(qd) if qd_des is None else qd_des
    e = q_des - q
    ed = qd_des - qd
    return g.kp * e + g.kd * ed


def pack_torque_action(tau_arm: np.ndarray, grip: float = -1.0) -> np.ndarray:
    """Panda JOINT_TORQUE action = 7 joint torques + 1 gripper."""
    tau = np.asarray(tau_arm, dtype=float).reshape(-1)
    if tau.size != 7:
        raise ValueError(f"expected 7 arm torques, got {tau.size}")
    return np.concatenate([tau, [float(grip)]])


def clip_tau(tau: np.ndarray, lim: float = 50.0) -> np.ndarray:
    return np.clip(np.asarray(tau, dtype=float), -lim, lim)
