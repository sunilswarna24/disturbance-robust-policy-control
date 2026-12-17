"""Pain-path harness: replay one Lift demo joint traj under absent vs present τ.

Absent: PD only (no gravity/ID). Present: gcomp + PD. Same q_des from hdf5.
No PolicyBridge — unlocks fair Controls comparison before BC-RNN.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import h5py
import numpy as np

from act_controls.franka_lift import ee_pos, joint_state, make_lift
from act_controls.metrics import track_stats
from act_controls.torque_plant import (
    clip_tau,
    gravity_torques,
    pack_torque_action,
    pd_torques,
)

DEMO = ROOT / "data" / "lift_ph" / "lift_ph_low_dim.hdf5"


def _load_demo(path: Path, ep: str = "demo_0") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        key = f"data/{ep}"
        if key not in f:
            # pick first demo
            ep = sorted(f["data"].keys())[0]
            key = f"data/{ep}"
        grp = f[key]
        # joint states: prefer robot0_joint_pos in obs, else states
        if "obs" in grp and "robot0_joint_pos" in grp["obs"]:
            q = np.asarray(grp["obs"]["robot0_joint_pos"], dtype=float)
        elif "states" in grp:
            # raw mujoco state — take first 7 arm joints (Panda)
            states = np.asarray(grp["states"], dtype=float)
            q = states[:, :7]
        else:
            raise KeyError(f"no joint traj in {key}; keys={list(grp.keys())}")
        actions = np.asarray(grp["actions"], dtype=float) if "actions" in grp else np.zeros((len(q), 7))
        # align lengths: actions are often T-1 vs obs T
        T = min(len(q), len(actions) + 1)
        q = q[:T]
        if len(actions) >= T:
            actions = actions[:T]
        else:
            # pad last
            pad = np.repeat(actions[-1:], T - len(actions), axis=0)
            actions = np.concatenate([actions, pad], axis=0)
        grips = actions[:, -1] if actions.shape[1] >= 7 else np.full(T, -1.0)
        return q, actions, grips


def _roll(mode: str, q_des: np.ndarray, grips: np.ndarray) -> dict:
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=max(len(q_des) + 10, 50))
    env.reset()
    # snap to first demo pose if possible
    robot = env.robots[0]
    try:
        robot.set_robot_joint_positions(q_des[0])
        env.sim.forward()
    except Exception:
        pass

    qs, qds, ees, taus = [], [], [], []
    for t in range(len(q_des)):
        q, qd = joint_state(env)
        des = q_des[t]
        if mode == "pd":
            tau = pd_torques(q, qd, des)
        elif mode == "gcomp_pd":
            tau = gravity_torques(env) + pd_torques(q, qd, des)
        else:
            raise ValueError(mode)
        tau = clip_tau(tau, 40.0)
        grip = float(grips[t]) if t < len(grips) else -1.0
        env.step(pack_torque_action(tau, grip=grip))
        qs.append(q)
        qds.append(des)
        ees.append(ee_pos(env))
        taus.append(tau)

    env.close()
    qs = np.asarray(qs)
    qds = np.asarray(qds)
    stats = track_stats(qs, qds, tau=np.asarray(taus))
    return {
        "mode": mode,
        "n_steps": int(len(qs)),
        **stats.as_dict(),
        "ee_path_len": float(np.sum(np.linalg.norm(np.diff(np.asarray(ees), axis=0), axis=-1))),
    }


def main(ep: str = "demo_0") -> int:
    if not DEMO.exists():
        print(f"missing {DEMO}; run scripts/fetch_lift_demos.py", file=sys.stderr)
        return 1

    q_des, actions, grips = _load_demo(DEMO, ep=ep)
    print(f"loaded {ep}: T={len(q_des)} action_dim={actions.shape[1]}")

    rows = [_roll("pd", q_des, grips), _roll("gcomp_pd", q_des, grips)]
    pd_row = rows[0]
    gc_row = rows[1]
    report = {
        "demo": str(DEMO.name),
        "ep": ep,
        "T": int(len(q_des)),
        "rows": rows,
        "gate_ok": bool(gc_row["q_rmse"] <= pd_row["q_rmse"] * 1.05),
        "note": "present (gcomp_pd) should track at least as well as absent (pd)",
    }
    out = ROOT / "results" / "lift_demo_torque_ablation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0 if report["gate_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
