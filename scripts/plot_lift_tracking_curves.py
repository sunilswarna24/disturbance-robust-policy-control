"""Tracking curves for one Lift demo under pd vs gcomp_pd (± disturbance)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from act_controls.franka_lift import (
    apply_ee_force,
    clear_ee_force,
    joint_state,
    make_lift,
)
from act_controls.limits import LimitConfig, TorqueLimiter
from act_controls.torque_plant import gravity_torques, pack_torque_action, pd_torques

DEMO = ROOT / "data" / "lift_ph" / "lift_ph_low_dim.hdf5"
FORCE = np.array([20.0, 0.0, -25.0])


def _traj(mode: str, q_des: np.ndarray, grips: np.ndarray, disturb: bool) -> np.ndarray:
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=max(len(q_des) + 10, 50))
    env.reset()
    try:
        env.robots[0].set_robot_joint_positions(q_des[0])
        env.sim.forward()
    except Exception:
        pass
    lim = TorqueLimiter(7, LimitConfig(tau_max=40.0))
    q0, qd0 = joint_state(env)
    tau0 = pd_torques(q0, qd0, q_des[0])
    if mode == "gcomp_pd":
        tau0 = gravity_torques(env) + tau0
    lim._prev = np.clip(tau0, -40.0, 40.0)
    mid0 = max(len(q_des) // 3, 1)
    mid1 = min(mid0 + max(len(q_des) // 10, 2), len(q_des) - 1)
    err = []
    for t in range(len(q_des)):
        if disturb and mid0 <= t < mid1:
            apply_ee_force(env, FORCE)
        else:
            clear_ee_force(env)
        q, qd = joint_state(env)
        tau = pd_torques(q, qd, q_des[t])
        if mode == "gcomp_pd":
            tau = gravity_torques(env) + tau
        tau = lim.apply(tau, 1.0 / 20.0)
        env.step(pack_torque_action(tau, grip=float(grips[t])))
        q_post, _ = joint_state(env)
        err.append(float(np.linalg.norm(q_des[t] - q_post)))
    clear_ee_force(env)
    env.close()
    return np.asarray(err), mid0, mid1


def main(ep: str = "demo_0") -> int:
    with h5py.File(DEMO, "r") as f:
        if f"data/{ep}" not in f:
            ep = sorted(f["data"].keys())[0]
        grp = f[f"data/{ep}"]
        q = np.asarray(grp["obs"]["robot0_joint_pos"], dtype=float)
        grips = np.asarray(grp["actions"], dtype=float)[:, -1]
        T = min(len(q), len(grips))
        q, grips = q[:T], grips[:T]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, disturb, title in zip(
        axes, [False, True], ["no disturbance", "EE wrench mid-traj"]
    ):
        t = np.arange(T) / 20.0
        for mode, color in [("pd", "#8c8c8c"), ("gcomp_pd", "#2a6f97")]:
            err, mid0, mid1 = _traj(mode, q, grips, disturb)
            ax.plot(t, err, color=color, label=mode, lw=1.6)
        if disturb:
            ax.axvspan(mid0 / 20.0, mid1 / 20.0, color="#c45c26", alpha=0.15, label="disturb")
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"$\|q - q_{des}\|$ (rad)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Lift demo tracking ({ep})", y=1.02)
    fig.tight_layout()
    out = ROOT / "results" / "lift_tracking_curves.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
