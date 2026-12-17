"""Wire OSC-style deltas into a JOINT_TORQUE plant (no PolicyBridge yet).

Pipeline per control step:
  action7 (Δpos, Δori, grip) → EE target update → Jacobian dq → q_des
  → absent PD or present gcomp+PD → τ action
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from act_controls.franka_lift import _arm_controller, ee_pos, joint_indices, joint_state
from act_controls.torque_plant import (
    JointPDGains,
    OSCDeltaTarget,
    clip_tau,
    gravity_torques,
    pack_torque_action,
    pd_torques,
)


@dataclass
class WireConfig:
    mode: str = "gcomp_pd"  # pd | gcomp_pd
    gains: JointPDGains | None = None
    tau_lim: float = 40.0
    ori_weight: float = 0.25


def _site_id(env) -> int:
    from act_controls.franka_lift import ee_site_name

    return int(env.sim.model.site_name2id(ee_site_name(env)))


def _mj_model_data(sim):
    """robosuite wrapper vs raw MjModel/MjData."""
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    return model, data


def jacobian_dq(env, dpos: np.ndarray, dori: np.ndarray | None = None) -> np.ndarray:
    """Map EE motion to arm joint dq via site Jacobian (position + optional ori)."""
    import mujoco

    sim = env.sim
    idxs = joint_indices(env)
    nv = int(sim.model.nv)
    sid = _site_id(env)
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    model, data = _mj_model_data(sim)
    mujoco.mj_jacSite(model, data, jacp, jacr, sid)
    Jp = jacp[:, idxs]
    if dori is None or np.allclose(dori, 0):
        return np.linalg.pinv(Jp) @ np.asarray(dpos, dtype=float)
    Jr = jacr[:, idxs]
    J = np.vstack([Jp, Jr])
    dx = np.concatenate([np.asarray(dpos, dtype=float), np.asarray(dori, dtype=float)])
    return np.linalg.pinv(J) @ dx


def step_wired(env, action7: np.ndarray, target: OSCDeltaTarget, cfg: WireConfig) -> dict:
    """One wired control step. Mutates ``target`` and steps ``env``."""
    a = np.asarray(action7, dtype=float).reshape(-1)
    grip = float(a[-1]) if a.size >= 7 else -1.0
    dpos = np.clip(a[:3], -target.max_pos_step, target.max_pos_step)
    dori = np.clip(a[3:6], -target.max_ori_step, target.max_ori_step) * cfg.ori_weight

    q, qd = joint_state(env)
    dq = jacobian_dq(env, dpos, dori)
    q_des = q + dq
    target.apply_delta(a[:7] if a.size >= 7 else np.pad(a, (0, 7 - a.size)))

    tau = pd_torques(q, qd, q_des, gains=cfg.gains)
    if cfg.mode == "gcomp_pd":
        tau = gravity_torques(env) + tau
    elif cfg.mode != "pd":
        raise ValueError(cfg.mode)
    tau = clip_tau(tau, cfg.tau_lim)
    env.step(pack_torque_action(tau, grip=grip))
    q_post, _ = joint_state(env)
    return {
        "q": q_post,
        "q_des": q_des,
        "tau": tau,
        "ee": ee_pos(env),
        "ee_target": target.pos.copy(),
    }
