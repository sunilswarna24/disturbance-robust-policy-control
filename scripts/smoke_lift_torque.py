"""Pain #3: JOINT_TORQUE Lift — gravity hold vs zero-τ collapse.

Proves we can plant τ into the same Franka Lift task before any bridge plumbing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from act_controls.franka_lift import ee_pos, joint_state, make_lift
from act_controls.torque_plant import (
    clip_tau,
    gravity_torques,
    pack_torque_action,
    pd_torques,
)


def _roll(env, mode: str, n_steps: int) -> dict:
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    q0, _ = joint_state(env)
    ee0 = ee_pos(env)
    q_hold = q0.copy()

    track = []
    for _ in range(n_steps):
        q, qd = joint_state(env)
        if mode == "zero":
            tau = np.zeros(7, dtype=float)
        elif mode == "gravity":
            tau = gravity_torques(env)
        elif mode == "gcomp_pd":
            tau = gravity_torques(env) + pd_torques(q, qd, q_hold)
        else:
            raise ValueError(mode)
        tau = clip_tau(tau, 40.0)
        env.step(pack_torque_action(tau, grip=-1.0))
        track.append(float(np.linalg.norm(q - q_hold)))

    q1, _ = joint_state(env)
    return {
        "mode": mode,
        "n_steps": n_steps,
        "q_err_rms": float(np.sqrt(np.mean(np.square(track)))),
        "q_err_final": float(np.linalg.norm(q1 - q0)),
        "ee_drift": float(np.linalg.norm(ee_pos(env) - ee0)),
        "ee0": ee0.tolist(),
        "ee1": ee_pos(env).tolist(),
    }


def main(n_steps: int = 100) -> int:
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=400)
    rows = []
    for mode in ("zero", "gravity", "gcomp_pd"):
        rows.append(_roll(env, mode, n_steps))
    env.close()

    report = {
        "controller": "JOINT_TORQUE",
        "use_torque_compensation": False,
        "action_dim_note": "7 tau + 1 gripper",
        "rows": rows,
        "pass_hint": "with compensation off, zero must sag; gcomp_pd must hold better",
    }
    # Gate: true zero sags; gravity+PD holds better
    z = next(r for r in rows if r["mode"] == "zero")
    g = next(r for r in rows if r["mode"] == "gcomp_pd")
    report["gate_ok"] = bool(
        z["q_err_rms"] > 0.05
        and g["q_err_rms"] < z["q_err_rms"]
        and g["ee_drift"] < z["ee_drift"]
    )

    out = ROOT / "results" / "smoke_lift_torque.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0 if report["gate_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
