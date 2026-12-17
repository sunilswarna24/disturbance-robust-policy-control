"""Phase A: same frozen BC-RNN — stock OSC vs TaskImpedanceController.

Fair compare on Colab pins (py3.11, mujoco 2.3.7, robosuite 1.4.1, robomimic 0.4).
Both modes run at control_freq=20 (exact same gripper speed & episode horizon);
ours recomputes operational-space impedance at 500 Hz across the 25 MuJoCo substeps.
Pass bar: ours success >= 0.8 and within ~0.2 of osc_stock.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from act_controls.franka_lift import check_success, make_lift, policy_obs_from_env
from act_controls.task_impedance import TaskImpedanceConfig, TaskImpedanceController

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
    return {"mode": "osc_stock", "success": ok, "steps": steps + 1, "mean_e_p": None}


def _roll_ours(policy, horizon: int, cfg: TaskImpedanceConfig) -> dict:
    ctrl = TaskImpedanceController(cfg)
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=horizon, ignore_done=True)
    policy.start_episode()
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    ctrl.reset(env)

    ok = False
    steps = 0
    e_means: list[float] = []
    e_maxs: list[float] = []
    tau_maxs: list[float] = []
    sat_fracs: list[float] = []
    n_inner = None
    plant_gcomp = None

    for steps in range(horizon):
        act = np.asarray(policy(policy_obs_from_env(obs)), dtype=float)
        info = ctrl.step(env, act)
        obs = info["obs"]
        e_means.append(float(info["mean_e_p"]))
        e_maxs.append(float(info["max_e_p"]))
        tau_maxs.append(float(info["max_tau"]))
        sat_fracs.append(float(info["sat_frac"]))
        n_inner = info["n_inner"]
        plant_gcomp = info["plant_has_gcomp"]
        ok = check_success(env)
        if ok:
            break
    env.close()
    return {
        "mode": "ours",
        "success": ok,
        "steps": steps + 1,
        "mean_e_p": float(np.mean(e_means)) if e_means else None,
        "max_e_p": float(np.max(e_maxs)) if e_maxs else None,
        "max_tau": float(np.max(tau_maxs)) if tau_maxs else None,
        "sat_frac": float(np.mean(sat_fracs)) if sat_fracs else None,
        "n_inner": n_inner,
        "plant_has_gcomp": plant_gcomp,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=CKPT_DEFAULT)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--device", default="auto")
    p.add_argument("--kp-pos", type=float, default=150.0)
    p.add_argument("--kp-ori", type=float, default=150.0)
    p.add_argument("--damping-ratio", type=float, default=1.0)
    p.add_argument("--nullspace-kp", type=float, default=10.0)
    p.add_argument("--tau-max", type=float, default=80.0)
    p.add_argument("--skip-ours", action="store_true")
    args = p.parse_args()

    if not args.ckpt.exists():
        print(f"missing {args.ckpt}", file=sys.stderr)
        return 1

    try:
        policy, _ = _load_policy(args.ckpt, args.device)
    except ImportError as e:
        print(f"robomimic/torch required: {e}", file=sys.stderr)
        return 2

    cfg = TaskImpedanceConfig(
        kp_pos=args.kp_pos,
        kp_ori=args.kp_ori,
        damping_ratio=args.damping_ratio,
        nullspace_kp=args.nullspace_kp,
        tau_max=args.tau_max,
        recovery_enable=False,
    )

    rows = []
    for i in range(args.n):
        r = _roll_osc(policy, args.horizon)
        r["ep"] = i
        rows.append(r)
        print(f"ep{i} osc_stock success={r['success']} steps={r['steps']}")

    if not args.skip_ours:
        for i in range(args.n):
            r = _roll_ours(policy, args.horizon, cfg)
            r["ep"] = i
            rows.append(r)
            print(
                f"ep{i} ours success={r['success']} steps={r['steps']} "
                f"mean_e_p={r['mean_e_p']:.4f} max_e_p={r['max_e_p']:.4f} "
                f"max_tau={r['max_tau']:.2f} sat_frac={r['sat_frac']:.3f} "
                f"plant_gcomp={r['plant_has_gcomp']}"
            )

    def rate(mode: str) -> float:
        xs = [r["success"] for r in rows if r["mode"] == mode]
        return float(sum(xs) / len(xs)) if xs else float("nan")

    osc_r = rate("osc_stock")
    ours_r = rate("ours")
    ours_rows = [r for r in rows if r["mode"] == "ours"]
    osc_rows = [r for r in rows if r["mode"] == "osc_stock"]
    kd_p, kd_r = cfg.resolved_kd()

    comparable = (
        (not args.skip_ours)
        and ours_r >= 0.8
        and (osc_r - ours_r) <= 0.2 + 1e-9
    )
    summary = {
        "n": args.n,
        "horizon": args.horizon,
        "osc_stock_success_rate": osc_r,
        "osc_stock_mean_steps": float(np.mean([r["steps"] for r in osc_rows])) if osc_rows else None,
        "ours_success_rate": ours_r,
        "ours_mean_steps": float(np.mean([r["steps"] for r in ours_rows])) if ours_rows else None,
        "ours_mean_e_p": (
            float(np.mean([r["mean_e_p"] for r in ours_rows if r["mean_e_p"] is not None]))
            if ours_rows
            else None
        ),
        "ours_max_e_p": (
            float(np.max([r["max_e_p"] for r in ours_rows if r["max_e_p"] is not None]))
            if ours_rows
            else None
        ),
        "ours_max_tau": (
            float(np.max([r["max_tau"] for r in ours_rows if r["max_tau"] is not None]))
            if ours_rows
            else None
        ),
        "ours_sat_frac": (
            float(np.mean([r["sat_frac"] for r in ours_rows if r["sat_frac"] is not None]))
            if ours_rows
            else None
        ),
        "plant_has_gcomp": ours_rows[0]["plant_has_gcomp"] if ours_rows else None,
        "phase_a_comparable": bool(comparable),
        "kp_pos": args.kp_pos,
        "kd_pos": kd_p,
        "kp_ori": args.kp_ori,
        "kd_ori": kd_r,
        "damping_ratio": args.damping_ratio,
        "nullspace_kp": args.nullspace_kp,
        "tau_max": args.tau_max,
        "recovery_enable": False,
    }
    report = {"summary": summary, "rows": rows}
    out = ROOT / "results" / "bc_rnn_parity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")
    if args.skip_ours:
        return 0 if osc_r > 0 else 3
    return 0 if comparable else 4


if __name__ == "__main__":
    raise SystemExit(main())
