"""Pain #4 gate: load zoo BC-RNN and run N stock OSC rollouts on Lift.

Uses our robosuite-1.5 Lift factory (ckpt metadata still says OSC_POSE, which
1.5 no longer accepts as a composite type). Exit 0 if success rate > 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CKPT = ROOT / "checkpoints" / "lift_ph_low_dim_epoch_1000_succ_100.pth"


def _policy_obs(obs: dict) -> dict:
    """Map robosuite 1.5 obs keys → robomimic v0.1 low-dim keys."""
    out = {
        "robot0_eef_pos": obs["robot0_eef_pos"],
        "robot0_eef_quat": obs["robot0_eef_quat"],
        "robot0_gripper_qpos": obs["robot0_gripper_qpos"],
    }
    if "object" in obs:
        out["object"] = obs["object"]
    elif "object-state" in obs:
        out["object"] = obs["object-state"]
    else:
        raise KeyError(f"no object obs; keys={list(obs)}")
    return out


def main(n: int = 3, horizon: int = 400) -> int:
    if not CKPT.exists():
        print(f"missing {CKPT}; run scripts/fetch_bc_rnn_lift.py first", file=sys.stderr)
        return 1

    try:
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.torch_utils as TorchUtils
    except ImportError as e:
        print(f"robomimic not importable: {e}", file=sys.stderr)
        return 2

    from act_controls.franka_lift import make_lift

    device = TorchUtils.get_torch_device(try_to_use_cuda=False)
    policy, _ckpt = FileUtils.policy_from_checkpoint(
        ckpt_path=str(CKPT), device=device, verbose=False
    )

    env = make_lift("OSC_POSE", control_freq=20, horizon=horizon, ignore_done=True)
    successes = []
    for i in range(n):
        policy.start_episode()
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        ok = False
        steps = 0
        for steps in range(horizon):
            act = policy(_policy_obs(obs))
            step = env.step(act)
            obs = step[0] if isinstance(step, tuple) else step
            if hasattr(env, "_check_success"):
                ok = bool(env._check_success())
            elif hasattr(env, "is_success"):
                r = env.is_success()
                ok = bool(r.get("task", False) if isinstance(r, dict) else r)
            if ok:
                break
        successes.append(ok)
        print(f"ep {i}: success={ok} steps={steps + 1}")

    env.close()
    rate = float(sum(successes)) / max(len(successes), 1)
    report = {
        "ckpt": CKPT.name,
        "n": n,
        "horizon": horizon,
        "successes": successes,
        "success_rate": rate,
        "gate_ok": rate > 0.0,
        "note": "wrapped make_lift(OSC_POSE); not env_from_checkpoint",
    }
    out = ROOT / "results" / "smoke_bc_rnn_stock.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["gate_ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
