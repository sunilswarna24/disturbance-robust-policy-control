"""Gravity/bias torque, joint PD, and Panda JOINT_TORQUE action helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class JointPDGains:
    kp: float = 80.0
    kd: float = 8.0


def gravity_torques(env) -> np.ndarray:
    """Coriolis and gravity bias torques from MuJoCo qfrc_bias (Panda arm joints)."""
    from policy_to_torque.franka_lift import qvel_indices

    idxs = qvel_indices(env)
    return np.asarray(env.sim.data.qfrc_bias[idxs], dtype=float).copy()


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
    """Pack 7 arm joint torques and 1 gripper command for Panda JOINT_TORQUE."""
    tau = np.asarray(tau_arm, dtype=float).reshape(-1)
    if tau.size != 7:
        raise ValueError(f"expected 7 arm torques, got {tau.size}")
    return np.concatenate([tau, [float(grip)]])


def clip_tau(tau: np.ndarray, lim: float = 50.0) -> np.ndarray:
    return np.clip(np.asarray(tau, dtype=float), -lim, lim)
