"""Closed-loop rollout: policy chunks → bridge → gate → ID → plant."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bridge import BridgeConfig, PolicyBridge
from .chunks import ChunkStreamConfig, SyntheticChunkPolicy
from .controller import ControllerGains, ControllerMode, ModelBasedController
from .gate import AuthorityGate, GateConfig
from .limits import LimitConfig, TorqueLimiter
from .plant import ArmPlant


@dataclass
class RolloutConfig:
    duration: float = 6.0
    mode: ControllerMode = ControllerMode.ID_PD
    gate: bool = True
    disturb_t: float | None = 3.0
    disturb_dur: float = 0.25
    disturb_force: tuple[float, float, float] = (28.0, 0.0, -12.0)
    seed: int = 0
    gains: ControllerGains = field(default_factory=ControllerGains)
    gate_cfg: GateConfig = field(default_factory=GateConfig)
    limit_cfg: LimitConfig = field(default_factory=LimitConfig)


@dataclass
class RolloutResult:
    t: np.ndarray
    q: np.ndarray
    q_des: np.ndarray
    tau: np.ndarray
    alpha: np.ndarray
    ee: np.ndarray
    track_rmse: float
    tau_rms: float
    jerk_rms: float
    alpha_mean: float


def run_rollout(cfg: RolloutConfig | None = None) -> RolloutResult:
    cfg = cfg or RolloutConfig()
    plant = ArmPlant()
    q0 = np.zeros(plant.nq)
    plant.reset(q0)

    bridge = PolicyBridge(BridgeConfig(dim=plant.nq, control_hz=1.0 / plant.dt))
    bridge.reset(q0)
    ctrl = ModelBasedController(plant.model, plant.data, mode=cfg.mode, gains=cfg.gains)
    gate_cfg = GateConfig(**{**cfg.gate_cfg.__dict__, "enabled": cfg.gate})
    gate = AuthorityGate(plant.nq, gate_cfg)
    gate.reset(q0)
    limiter = TorqueLimiter(plant.nq, cfg.limit_cfg)
    limiter.reset()
    policy = SyntheticChunkPolicy(ChunkStreamConfig(dim=plant.nq, seed=cfg.seed))

    n = int(cfg.duration / plant.dt)
    t = np.zeros(n)
    q_log = np.zeros((n, plant.nq))
    qd_log = np.zeros((n, plant.nq))
    qdes_log = np.zeros((n, plant.nq))
    tau_log = np.zeros((n, plant.nq))
    alpha_log = np.zeros(n)
    ee_log = np.zeros((n, 3))

    policy_dt = 1.0 / bridge.cfg.policy_hz
    next_chunk_t = 0.0
    tau_fb_prev = np.zeros(plant.nq)

    for i in range(n):
        ti = i * plant.dt
        if ti + 1e-12 >= next_chunk_t:
            bridge.push_chunk(policy.chunk_at(ti), ti)
            next_chunk_t += policy_dt

        q = plant.qpos()
        qd = plant.qvel()
        q_pol, qd_pol, qdd_pol = bridge.reference(ti)

        # Gate from tracking error + previous-step PD effort (no algebraic loop).
        e_pol = q_pol - q
        q_des, qd_des, qdd_des, alpha = gate.update(
            e_pol, tau_fb_prev, q_pol, qd_pol, qdd_pol, plant.dt
        )

        tau, tau_fb = ctrl.torque(q, qd, q_des, qd_des, qdd_des)
        tau_fb_prev = tau_fb
        tau = limiter.apply(tau, plant.dt)

        if cfg.disturb_t is not None and cfg.disturb_t <= ti < cfg.disturb_t + cfg.disturb_dur:
            plant.apply_ee_force(np.asarray(cfg.disturb_force, float))
        else:
            plant.clear_ee_force()

        plant.step(tau)

        t[i] = ti
        q_log[i] = q
        qd_log[i] = qd
        qdes_log[i] = q_des
        tau_log[i] = tau
        alpha_log[i] = alpha
        ee_log[i] = plant.ee_pos()

    err = qdes_log - q_log
    track_rmse = float(np.sqrt(np.mean(err**2)))
    tau_rms = float(np.sqrt(np.mean(tau_log**2)))
    # Joint jerk proxy from velocity second difference.
    if n > 2:
        j = np.diff(qd_log, n=2, axis=0) / (plant.dt**2)
        jerk_rms = float(np.sqrt(np.mean(j**2)))
    else:
        jerk_rms = 0.0

    return RolloutResult(
        t=t,
        q=q_log,
        q_des=qdes_log,
        tau=tau_log,
        alpha=alpha_log,
        ee=ee_log,
        track_rmse=track_rmse,
        tau_rms=tau_rms,
        jerk_rms=jerk_rms,
        alpha_mean=float(np.mean(alpha_log)),
    )
