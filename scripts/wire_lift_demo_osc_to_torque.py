"""#2: OSC demo actions → fixed Jacobian q_des → JOINT_TORQUE absent/present.

Precompute one q_des stream (jac at demo configurations + demo OSC deltas),
then track it under pd vs gcomp_pd so both modes share the same command.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import h5py
import numpy as np

from act_controls.franka_lift import joint_state, make_lift
from act_controls.metrics import track_stats
from act_controls.osc_to_torque import jacobian_dq
from act_controls.torque_plant import (
    clip_tau,
    gravity_torques,
    pack_torque_action,
    pd_torques,
)

DEMO = ROOT / "data" / "lift_ph" / "lift_ph_low_dim.hdf5"


def _precompute_q_des(actions: np.ndarray, q_demo: np.ndarray) -> np.ndarray:
    """Build q_des[t] = q_demo[t] + clip(J(q_demo[t])^+ @ dpos_t)."""
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=50)
    env.reset()
    T = min(len(actions), len(q_demo))
    q_des = np.zeros_like(q_demo[:T])
    for t in range(T):
        try:
            env.robots[0].set_robot_joint_positions(q_demo[t])
            env.sim.forward()
        except Exception:
            pass
        dpos = np.clip(actions[t, :3], -0.05, 0.05)
        dq = jacobian_dq(env, dpos, None)
        dq = np.clip(dq, -0.1, 0.1)
        q_des[t] = q_demo[t] + dq
    env.close()
    return q_des


def _track(mode: str, q_des: np.ndarray, grips: np.ndarray) -> dict:
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=max(len(q_des) + 10, 50))
    env.reset()
    try:
        env.robots[0].set_robot_joint_positions(q_des[0])
        env.sim.forward()
    except Exception:
        pass
    qs, qds, taus = [], [], []
    for t in range(len(q_des)):
        q, qd = joint_state(env)
        tau = pd_torques(q, qd, q_des[t])
        if mode == "gcomp_pd":
            tau = gravity_torques(env) + tau
        tau = clip_tau(tau, 40.0)
        env.step(pack_torque_action(tau, grip=float(grips[t])))
        q_post, _ = joint_state(env)
        qs.append(q_post)
        qds.append(q_des[t])
        taus.append(tau)
    env.close()
    stats = track_stats(np.asarray(qs), np.asarray(qds), tau=np.asarray(taus))
    return {"mode": f"wire_{mode}", "n_steps": len(q_des), **stats.as_dict()}


def main(ep: str = "demo_0") -> int:
    if not DEMO.exists():
        print(f"missing {DEMO}", file=sys.stderr)
        return 1
    with h5py.File(DEMO, "r") as f:
        if f"data/{ep}" not in f:
            ep = sorted(f["data"].keys())[0]
        grp = f[f"data/{ep}"]
        actions = np.asarray(grp["actions"], dtype=float)
        q_demo = np.asarray(grp["obs"]["robot0_joint_pos"], dtype=float)

    grips = actions[:, -1]
    q_des = _precompute_q_des(actions, q_demo)
    rows = [_track("pd", q_des, grips), _track("gcomp_pd", q_des, grips)]
    report = {
        "ep": ep,
        "rows": rows,
        "gate_ok": bool(rows[1]["q_rmse"] < rows[0]["q_rmse"]),
        "note": "fixed OSC→Jac q_des; present (gcomp_pd) must beat absent (pd)",
    }
    out = ROOT / "results" / "lift_wire_osc_to_torque.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0 if report["gate_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
