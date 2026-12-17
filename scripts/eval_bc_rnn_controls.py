"""Frozen BC-RNN on Lift: stock OSC (absent) vs wired JOINT_TORQUE (present).

Run on the Colab pin stack (py3.11, mujoco 2.3.7, robosuite 1.4.1, robomimic 0.4).
Local Windows 1.5 will load the policy but OSC stock success is expected ~0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from act_controls.franka_lift import (
    check_success,
    ee_pos,
    make_lift,
    policy_obs_from_env,
)
from act_controls.osc_to_torque import WireConfig, step_wired
from act_controls.torque_plant import OSCDeltaTarget

CKPT_DEFAULT = ROOT / "checkpoints" / "lift_ph_low_dim_epoch_1000_succ_100.pth"


def _load_policy(ckpt: Path, device_str: str = "auto"):
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.torch_utils as TorchUtils

    if device_str == "auto":
        device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    else:
        import torch

        device = torch.device(device_str)
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=str(ckpt), device=device, verbose=False
    )
    return policy, ckpt_dict


def _roll_osc(policy, horizon: int) -> dict:
    env = make_lift("OSC_POSE", control_freq=20, horizon=horizon, ignore_done=True)
    policy.start_episode()
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    ok = False
    steps = 0
    for steps in range(horizon):
        act = policy(policy_obs_from_env(obs))
        step = env.step(act)
        obs = step[0] if isinstance(step, tuple) else step
        ok = check_success(env)
        if ok:
            break
    env.close()
    return {"mode": "osc_stock", "success": ok, "steps": steps + 1}


def _roll_torque(policy, horizon: int, mode: str, tau_max: float = 40.0) -> dict:
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=horizon, ignore_done=True)
    policy.start_episode()
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    target = OSCDeltaTarget(pos=ee_pos(env), axis_angle=np.zeros(3))
    cfg = WireConfig(mode=mode, tau_lim=tau_max)

    ok = False
    steps = 0
    q_errs = []
    for steps in range(horizon):
        act = np.asarray(policy(policy_obs_from_env(obs)), dtype=float)
        info = step_wired(env, act, target, cfg)
        q_errs.append(float(np.linalg.norm(info["q"] - info["q_des"])))
        if hasattr(env, "_get_observations"):
            obs = env._get_observations()
        ok = check_success(env)
        if ok:
            break
    env.close()
    return {
        "mode": f"torque_{mode}",
        "success": ok,
        "steps": steps + 1,
        "q_cmd_rmse": float(np.sqrt(np.mean(np.square(q_errs)))) if q_errs else None,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=CKPT_DEFAULT)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--device", default="auto")
    p.add_argument("--skip-torque", action="store_true")
    args = p.parse_args()

    if not args.ckpt.exists():
        print(f"missing {args.ckpt}", file=sys.stderr)
        return 1

    try:
        policy, _ = _load_policy(args.ckpt, args.device)
    except ImportError as e:
        print(f"robomimic/torch required: {e}", file=sys.stderr)
        return 2

    rows = []
    for i in range(args.n):
        r = _roll_osc(policy, args.horizon)
        r["ep"] = i
        rows.append(r)
        print(f"ep{i} osc_stock success={r['success']} steps={r['steps']}")

    if not args.skip_torque:
        for mode in ("pd", "gcomp_pd"):
            for i in range(args.n):
                r = _roll_torque(policy, args.horizon, mode)
                r["ep"] = i
                rows.append(r)
                print(
                    f"ep{i} torque_{mode} success={r['success']} "
                    f"steps={r['steps']} q_cmd_rmse={r['q_cmd_rmse']}"
                )

    def rate(mode: str) -> float:
        xs = [r["success"] for r in rows if r["mode"] == mode]
        return float(sum(xs) / len(xs)) if xs else float("nan")

    summary = {
        "n": args.n,
        "horizon": args.horizon,
        "osc_stock_success_rate": rate("osc_stock"),
        "torque_pd_success_rate": rate("torque_pd"),
        "torque_gcomp_pd_success_rate": rate("torque_gcomp_pd"),
        "osc_gate_ok": rate("osc_stock") > 0,
    }
    report = {"summary": summary, "rows": rows}
    out = ROOT / "results" / "bc_rnn_controls_ablation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")
    # Pass if OSC stock works (Colab). Torque rates are informational until tuned.
    return 0 if summary["osc_gate_ok"] or args.skip_torque else 3


if __name__ == "__main__":
    raise SystemExit(main())
