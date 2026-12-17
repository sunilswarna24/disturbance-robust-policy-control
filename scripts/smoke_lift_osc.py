"""Pain #2: open Franka Lift under OSC_POSE, print obs/action, take N random steps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from act_controls.franka_lift import ee_pos, joint_state, make_lift, obs_summary


def main(n_steps: int = 20) -> int:
    env = make_lift("OSC_POSE", control_freq=20, horizon=400)
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    q, qd = joint_state(env)
    report = {
        "controller": "OSC_POSE",
        "action_dim": int(env.action_dim),
        "obs_shapes": {k: list(v) for k, v in obs_summary(obs).items()},
        "q0": q.tolist(),
        "ee0": ee_pos(env).tolist(),
    }

    rewards = []
    for _ in range(n_steps):
        a = np.zeros(env.action_dim, dtype=float)
        # tiny random OSC deltas + open gripper
        a[:6] = np.random.uniform(-0.02, 0.02, size=6)
        a[-1] = -1.0
        step = env.step(a)
        obs = step[0] if isinstance(step, tuple) else step
        r = step[1] if isinstance(step, tuple) and len(step) > 1 else 0.0
        rewards.append(float(r))

    q1, _ = joint_state(env)
    report["n_steps"] = n_steps
    report["reward_sum"] = float(np.sum(rewards))
    report["q_delta_rms"] = float(np.sqrt(np.mean((q1 - q) ** 2)))
    report["ee1"] = ee_pos(env).tolist()
    env.close()

    out = ROOT / "results" / "smoke_lift_osc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
