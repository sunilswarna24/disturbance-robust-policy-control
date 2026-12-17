"""Stock OSC absent baseline: replay demo actions on Lift OSC_POSE."""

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

DEMO = ROOT / "data" / "lift_ph" / "lift_ph_low_dim.hdf5"


def main(ep: str = "demo_0") -> int:
    if not DEMO.exists():
        print(f"missing {DEMO}; run scripts/fetch_lift_demos.py", file=sys.stderr)
        return 1

    with h5py.File(DEMO, "r") as f:
        if f"data/{ep}" not in f:
            ep = sorted(f["data"].keys())[0]
        grp = f[f"data/{ep}"]
        actions = np.asarray(grp["actions"], dtype=float)
        q_ref = np.asarray(grp["obs"]["robot0_joint_pos"], dtype=float)

    env = make_lift("OSC_POSE", control_freq=20, horizon=max(len(actions) + 10, 50))
    env.reset()
    qs, qdes, rewards = [], [], []
    success = False
    T = min(len(actions), len(q_ref))
    for t in range(T):
        a = actions[t]
        if a.shape[0] < env.action_dim:
            a = np.pad(a, (0, env.action_dim - a.shape[0]))
        step = env.step(a[: env.action_dim])
        r = float(step[1]) if isinstance(step, tuple) else 0.0
        rewards.append(r)
        q, _ = joint_state(env)
        qs.append(q)
        qdes.append(q_ref[min(t, len(q_ref) - 1)])
        if hasattr(env, "_check_success"):
            success = bool(env._check_success())
        elif hasattr(env, "is_success"):
            success = bool(env.is_success().get("task", False))

    env.close()
    stats = track_stats(np.asarray(qs), np.asarray(qdes))
    report = {
        "mode": "osc_stock",
        "ep": ep,
        "T": T,
        "success": success,
        "reward_sum": float(np.sum(rewards)),
        **stats.as_dict(),
    }
    out = ROOT / "results" / "lift_demo_osc_replay.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
