"""Operational-space task impedance on JOINT_TORQUE (+ optional Momentum DOB).

Policy EE deltas (OSC_POSE language, relative to current EE pose) →
high-rate (500 Hz) operational-space impedance:
    tau = J^T Lambda (Kp e - Kd x_dot) + tau_null + tau_g + tau_dob
executed across the MuJoCo substeps of a 20 Hz Lift environment so gripper speed,
horizon, and observable updates stay identical to stock OSC_POSE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from policy_to_torque.dob import DOBConfig, MomentumDOB
from policy_to_torque.franka_lift import (
    _arm_controller,
    ee_pos,
    ee_site_name,
    joint_state,
    plant_adds_torque_compensation,
    qvel_indices,
)
from policy_to_torque.limits import LimitConfig, TorqueLimiter
from policy_to_torque.torque_plant import gravity_torques, pack_torque_action


def _mj_model_data(sim):
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    return model, data


def rotvec_to_mat(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float).reshape(3)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=float,
    )
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def mat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Log map SO(3) -> R^3, safe near theta = 0 and theta = pi."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    cos_th = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    th = float(np.arccos(cos_th))
    if th < 1e-12:
        return np.zeros(3)
    if np.pi - th < 1e-4:
        diag = np.maximum((np.diag(R) + 1.0) * 0.5, 0.0)
        i = int(np.argmax(diag))
        ki = float(np.sqrt(diag[i]))
        if ki < 1e-12:
            return np.array([th, 0.0, 0.0])
        k = np.zeros(3)
        k[i] = ki
        for j in range(3):
            if j != i:
                k[j] = 0.5 * (R[i, j] + R[j, i]) / (2.0 * ki)
        n = float(np.linalg.norm(k))
        return (k / max(n, 1e-12)) * th
    w = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=float,
    )
    return (w / (2.0 * np.sin(th))) * th


def scale_osc_action(
    action7: np.ndarray,
    *,
    max_pos: float = 0.05,
    max_ori: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Clip [-1, 1] then map to physical EE deltas + grip (zoo OSC language)."""
    a = np.asarray(action7, dtype=float).reshape(-1)
    if a.size < 6:
        raise ValueError(f"expected >=6 action dims, got {a.size}")
    u = np.clip(a[:6], -1.0, 1.0)
    dpos = u[:3] * float(max_pos)
    dori = u[3:6] * float(max_ori)
    grip = float(a[6]) if a.size >= 7 else -1.0
    return dpos, dori, grip


def ee_rot(env) -> np.ndarray:
    """Live EE rotation matrix from the controller site (3x3)."""
    sid = int(env.sim.model.site_name2id(ee_site_name(env)))
    return np.asarray(env.sim.data.site_xmat[sid], dtype=float).reshape(3, 3).copy()


def site_jacobian(env) -> np.ndarray:
    """6x7 site Jacobian for the Panda arm joints [Jp; Jr]."""
    import mujoco

    sim = env.sim
    idxs = qvel_indices(env)
    nv = int(sim.model.nv)
    sid = int(sim.model.site_name2id(ee_site_name(env)))
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    model, data = _mj_model_data(sim)
    mujoco.mj_jacSite(model, data, jacp, jacr, sid)
    return np.vstack([jacp[:, idxs], jacr[:, idxs]])


def arm_mass_matrix(env) -> np.ndarray:
    """7x7 joint-space inertia matrix M(q) for the Panda arm joints."""
    import mujoco

    sim = env.sim
    idxs = qvel_indices(env)
    nv = int(sim.model.nv)
    model, data = _mj_model_data(sim)
    M_full = np.zeros((nv, nv), dtype=np.float64, order="C")
    mujoco.mj_fullM(model, M_full, data.qM)
    return M_full[np.ix_(idxs, idxs)]


def opspace_matrices(
    M: np.ndarray,
    J: np.ndarray,
    *,
    pinv_rcond: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute operational-space inertia matrices (Lambda) and nullspace projector N."""
    M_inv = np.linalg.inv(M)
    Jp = J[:3]
    Jr = J[3:]

    lambda_full = np.linalg.pinv(J @ M_inv @ J.T, rcond=pinv_rcond)
    lambda_pos = np.linalg.pinv(Jp @ M_inv @ Jp.T, rcond=pinv_rcond)
    lambda_ori = np.linalg.pinv(Jr @ M_inv @ Jr.T, rcond=pinv_rcond)

    J_bar = M_inv @ J.T @ lambda_full
    N = np.eye(J.shape[1]) - J_bar @ J
    return lambda_full, lambda_pos, lambda_ori, N


@dataclass
class TaskImpedanceConfig:
    max_pos: float = 0.05
    max_ori: float = 0.5
    kp_pos: float = 150.0
    kp_ori: float = 150.0
    damping_ratio: float = 1.0
    kd_pos: float | None = None  # defaults to 2 * damping_ratio * sqrt(kp_pos)
    kd_ori: float | None = None  # defaults to 2 * damping_ratio * sqrt(kp_ori)
    nullspace_kp: float = 10.0
    uncouple_pos_ori: bool = True
    pinv_rcond: float = 1e-4
    tau_max: float = 80.0
    dtau_max: float = 8000.0  # N·m/s
    # Phase B: 500 Hz Generalized Momentum DOB (off in Phase A baseline)
    dob_enable: bool = False
    dob_gain: float = 40.0  # rad/s
    dob_beta: float = 0.90  # cancellation fraction [0, 1)
    dob_max_tau: float = 40.0  # N·m cap
    dob_act_frac: float = 0.65  # max fraction of per-joint actuator range

    def resolved_kd(self) -> tuple[float, float]:
        kd_p = (
            float(self.kd_pos)
            if self.kd_pos is not None
            else 2.0 * float(self.damping_ratio) * float(np.sqrt(self.kp_pos))
        )
        kd_r = (
            float(self.kd_ori)
            if self.kd_ori is not None
            else 2.0 * float(self.damping_ratio) * float(np.sqrt(self.kp_ori))
        )
        return kd_p, kd_r


class TaskImpedanceController:
    """OSC-compatible operational-space impedance (+ optional DOB) on 20 Hz JOINT_TORQUE."""

    def __init__(self, cfg: TaskImpedanceConfig | None = None):
        self.cfg = cfg or TaskImpedanceConfig()
        self.p_des = np.zeros(3)
        self.R_des = np.eye(3)
        self.q_null = np.zeros(7)
        self._grip = -1.0
        self._plant_gcomp = False
        self._act_min = np.full(7, -self.cfg.tau_max, dtype=float)
        self._act_max = np.full(7, self.cfg.tau_max, dtype=float)
        self.limiter = TorqueLimiter(
            7, LimitConfig(tau_max=self.cfg.tau_max, dtau_max=self.cfg.dtau_max)
        )
        self.dob = MomentumDOB(
            7,
            DOBConfig(
                gain=self.cfg.dob_gain,
                beta=self.cfg.dob_beta,
                max_tau=self.cfg.dob_max_tau,
                act_frac=self.cfg.dob_act_frac,
            ),
        )

    def reset(self, env) -> None:
        self.p_des = ee_pos(env)
        self.R_des = ee_rot(env)
        q0, qd0 = joint_state(env)
        self.q_null = q0.copy()
        self._grip = -1.0
        self._plant_gcomp = plant_adds_torque_compensation(env)
        arm = _arm_controller(env)
        if hasattr(arm, "actuator_min") and hasattr(arm, "actuator_max"):
            self._act_min = np.asarray(arm.actuator_min, dtype=float).copy()
            self._act_max = np.asarray(arm.actuator_max, dtype=float).copy()
        else:
            self._act_min = np.full(7, -self.cfg.tau_max, dtype=float)
            self._act_max = np.full(7, self.cfg.tau_max, dtype=float)
        self.limiter.reset(init_tau=gravity_torques(env))
        self.dob.reset(arm_mass_matrix(env), qd0)

    def set_action(
        self,
        action7: np.ndarray,
        p_curr: np.ndarray,
        R_curr: np.ndarray,
        origin_ori: np.ndarray | None = None,
    ) -> None:
        """Set EE target relative to CURRENT EE pose (OSC_POSE achieved-delta semantics)."""
        dpos, dori, grip = scale_osc_action(
            action7, max_pos=self.cfg.max_pos, max_ori=self.cfg.max_ori
        )
        if origin_ori is not None:
            R_base = np.asarray(origin_ori, dtype=float).reshape(3, 3)
            dpos = R_base @ dpos
            dori = R_base @ dori
        self.p_des = np.asarray(p_curr, dtype=float).reshape(3) + dpos
        self.R_des = rotvec_to_mat(dori) @ np.asarray(R_curr, dtype=float).reshape(3, 3)
        self._grip = grip

    def _gains(self) -> tuple[np.ndarray, np.ndarray]:
        kd_p, kd_r = self.cfg.resolved_kd()
        kp = np.array(
            [
                self.cfg.kp_pos,
                self.cfg.kp_pos,
                self.cfg.kp_pos,
                self.cfg.kp_ori,
                self.cfg.kp_ori,
                self.cfg.kp_ori,
            ],
            dtype=float,
        )
        kd = np.array([kd_p, kd_p, kd_p, kd_r, kd_r, kd_r], dtype=float)
        return kp, kd

    def compute_tau(self, env, *, dt: float = 0.002) -> tuple[np.ndarray, np.ndarray, dict]:
        """Compute total desired joint torque and plant command torque at live state."""
        q, qd = joint_state(env)
        p = ee_pos(env)
        R = ee_rot(env)
        e_p = self.p_des - p
        e_r = mat_to_rotvec(self.R_des @ R.T)

        J = site_jacobian(env)
        M = arm_mass_matrix(env)
        lambda_full, lambda_pos, lambda_ori, N = opspace_matrices(
            M, J, pinv_rcond=self.cfg.pinv_rcond
        )

        # Always update DOB for diagnostics; inject compensation only if dob_enable
        r_est = self.dob.update(M, qd, dt)
        tau_dob = (
            self.dob.compensation(self._act_max)
            if self.cfg.dob_enable
            else np.zeros(7, dtype=float)
        )

        twist = J @ qd
        kp, kd = self._gains()
        a_des = kp * np.concatenate([e_p, e_r]) - kd * twist

        if self.cfg.uncouple_pos_ori:
            F = np.concatenate([lambda_pos @ a_des[:3], lambda_ori @ a_des[3:]])
        else:
            F = lambda_full @ a_des

        tau_null = np.zeros(7, dtype=float)
        if self.cfg.nullspace_kp > 0.0:
            kd_n = 2.0 * float(np.sqrt(self.cfg.nullspace_kp))
            q_dd_null = self.cfg.nullspace_kp * (self.q_null - q) - kd_n * qd
            tau_null = N.T @ (M @ q_dd_null)

        tau_g = gravity_torques(env)
        tau_raw = J.T @ F + tau_null + tau_g + tau_dob
        tau_total = self.limiter.apply(tau_raw, dt)
        tau_applied = np.clip(tau_total, self._act_min, self._act_max)
        saturated = bool(
            np.any(np.abs(tau_raw) >= self.cfg.tau_max - 1e-6)
            or np.any(tau_total <= self._act_min + 1e-6)
            or np.any(tau_total >= self._act_max - 1e-6)
        )

        # Feed actual actuator-clipped torque into DOB (anti-windup under saturation)
        self.dob.record_command(tau_applied, tau_g, M, qd)

        # Cancel robosuite 1.4.1's unconditional internal torque_compensation
        tau_cmd = tau_total - tau_g if self._plant_gcomp else tau_total

        info = {
            "e_p": e_p,
            "e_r": e_r,
            "e_p_norm": float(np.linalg.norm(e_p)),
            "e_r_norm": float(np.linalg.norm(e_r)),
            "twist": twist,
            "F": F,
            "r_est": r_est,
            "r_est_norm": float(np.linalg.norm(r_est)),
            "tau_dob": tau_dob,
            "tau_raw": tau_raw,
            "tau": tau_total,
            "tau_applied": tau_applied,
            "tau_cmd": tau_cmd,
            "max_abs_tau": float(np.max(np.abs(tau_applied))),
            "saturated": saturated,
            "p": p,
            "p_des": self.p_des.copy(),
        }
        return tau_total, tau_cmd, info

    def step(self, env, action7: np.ndarray) -> dict:
        """One 20 Hz policy step executed with high-rate (500 Hz) inner impedance."""
        if getattr(env, "done", False):
            raise ValueError("executing action in terminated episode")

        arm = _arm_controller(env)
        origin_ori = getattr(arm, "origin_ori", None)
        lite = bool(getattr(env, "lite_physics", False))
        dt = float(getattr(env, "model_timestep", env.sim.model.opt.timestep))
        control_dt = float(getattr(env, "control_timestep", 0.05))
        n_sub = max(1, int(round(control_dt / dt)))

        env.timestep += 1
        e_norms: list[float] = []
        max_taus: list[float] = []
        r_norms: list[float] = []
        sats: list[bool] = []
        last: dict = {}
        act8 = np.zeros(8, dtype=float)

        for i in range(n_sub):
            if lite:
                env.sim.step1()
            else:
                env.sim.forward()

            if i == 0:
                self.set_action(action7, ee_pos(env), ee_rot(env), origin_ori=origin_ori)

            _, tau_cmd, info = self.compute_tau(env, dt=dt)
            act8 = pack_torque_action(tau_cmd, grip=self._grip)

            if i == 0:
                env._pre_action(act8, policy_step=True)
            else:
                arm.set_goal(tau_cmd)
                env._pre_action(act8, policy_step=False)

            if lite:
                env.sim.step2()
            else:
                env.sim.step()
            env._update_observables()

            e_norms.append(info["e_p_norm"])
            max_taus.append(info["max_abs_tau"])
            r_norms.append(info["r_est_norm"])
            sats.append(info["saturated"])
            last = info

        env.cur_time += control_dt
        reward, done, env_info = env._post_action(act8)
        obs = env._get_observations()

        last["obs"] = obs
        last["reward"] = float(reward)
        last["done"] = bool(done)
        last["env_info"] = env_info
        last["mean_e_p"] = float(np.mean(e_norms)) if e_norms else 0.0
        last["max_e_p"] = float(np.max(e_norms)) if e_norms else 0.0
        last["max_tau"] = float(np.max(max_taus)) if max_taus else 0.0
        last["mean_r_norm"] = float(np.mean(r_norms)) if r_norms else 0.0
        last["max_r_norm"] = float(np.max(r_norms)) if r_norms else 0.0
        last["sat_frac"] = float(np.mean(sats)) if sats else 0.0
        last["n_inner"] = n_sub
        last["grip"] = self._grip
        last["plant_has_gcomp"] = self._plant_gcomp
        return last
