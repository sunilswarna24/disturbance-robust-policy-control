"""Absent-only: frozen BC-RNN + stock OSC under disturbance sweep.

Hypothesis: if success drops vs `none`, disturbance rejection is a real painpoint
worth a model-based inner loop. If not, don't force that project angle.

Run on Colab pins (py3.11, mujoco 2.3.7, robosuite 1.4.1, robomimic 0.4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from act_controls.disturbance import (
    FORCE_SCALES,
    DisturbRuntime,
    apply_force_or_clear,
    baseline_scenarios,
    scale_scenario,
)
from act_controls.franka_lift import (
    check_success,
    make_lift,
    policy_obs_from_env,
)

CKPT_DEFAULT = ROOT / "checkpoints" / "lift_ph_low_dim_epoch_1000_succ_100.pth"


def _load_policy(ckpt: Path):
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.torch_utils as TorchUtils

    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    policy, _ = FileUtils.policy_from_checkpoint(
        ckpt_path=str(ckpt), device=device, verbose=False
    )
    return policy


def _rollout(policy, scenario_scaled, horizon: int, seed: int | None = None) -> dict:
    env = make_lift("OSC_POSE", control_freq=20, horizon=horizon, ignore_done=True)
    if seed is not None and hasattr(env, "seed"):
        try:
            env.seed(seed)
        except Exception:
            pass
    policy.start_episode()
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    rt = DisturbRuntime(scenario_scaled)
    rt.on_reset(obs)

    ok = False
    steps = 0
    ee_peak = 0.0
    cube_z0 = float(obs["cube_pos"][2]) if "cube_pos" in obs else float(np.asarray(obs.get("object", obs["object-state"]))[2])
    cube_z_max = cube_z0
    force_on_steps = 0
    ee0 = np.asarray(obs["robot0_eef_pos"], dtype=float)

    for steps in range(horizon):
        f = rt.force_at(steps, obs)
        apply_force_or_clear(env, f)
        if f is not None:
            force_on_steps += 1
        act = policy(policy_obs_from_env(obs))
        step = env.step(act)
        obs = step[0] if isinstance(step, tuple) else step
        ee = np.asarray(obs["robot0_eef_pos"], dtype=float)
        ee_peak = max(ee_peak, float(np.linalg.norm(ee - ee0)))
        if "cube_pos" in obs:
            cube_z_max = max(cube_z_max, float(obs["cube_pos"][2]))
        ok = check_success(env)
        if ok:
            break

    apply_force_or_clear(env, None)
    env.close()
    return {
        "success": bool(ok),
        "steps": int(steps + 1),
        "ee_peak_from_start": ee_peak,
        "cube_z_lift": float(cube_z_max - cube_z0),
        "force_on_steps": force_on_steps,
        "scenario": scenario_scaled.name,
        "force_N": list(scenario_scaled.force_N),
        "phase": scenario_scaled.phase,
        "description": scenario_scaled.description,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=CKPT_DEFAULT)
    p.add_argument("--n", type=int, default=5, help="episodes per (scenario, scale)")
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=list(FORCE_SCALES),
        help="force magnitude scales (N) for directional scenarios",
    )
    p.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="subset of scenario names (default: all)",
    )
    args = p.parse_args()

    if not args.ckpt.exists():
        print(f"missing {args.ckpt}", file=sys.stderr)
        return 1
    try:
        policy = _load_policy(args.ckpt)
    except ImportError as e:
        print(f"need robomimic on Colab pin stack: {e}", file=sys.stderr)
        return 2

    catalog = baseline_scenarios()
    if args.scenarios:
        catalog = [s for s in catalog if s.name in set(args.scenarios)]

    rows = []
    for sc in catalog:
        scales = [0.0] if sc.name == "none" else list(args.scales)
        # skip duplicate none×nonzero
        for scale in scales:
            if sc.name != "none" and scale <= 0:
                continue
            scaled = scale_scenario(sc, scale if sc.name != "none" else 0.0)
            ep_rows = []
            for i in range(args.n):
                r = _rollout(policy, scaled, args.horizon, seed=1000 + i)
                r["ep"] = i
                r["scale_N"] = float(scale if sc.name != "none" else 0.0)
                ep_rows.append(r)
                print(
                    f"{scaled.name} scale={r['scale_N']:.0f} ep{i}: "
                    f"success={r['success']} steps={r['steps']} "
                    f"ee_peak={r['ee_peak_from_start']:.3f} "
                    f"force_steps={r['force_on_steps']}"
                )
            rate = float(sum(x["success"] for x in ep_rows) / len(ep_rows))
            rows.extend(ep_rows)
            print(f"  → success_rate={rate:.2f}")

    # summarize
    summary = {}
    keys = {(r["scenario"], r["scale_N"]) for r in rows}
    for scen, scale in sorted(keys, key=lambda x: (x[0], x[1])):
        xs = [r for r in rows if r["scenario"] == scen and r["scale_N"] == scale]
        summary[f"{scen}|scale={scale}"] = {
            "n": len(xs),
            "success_rate": float(sum(r["success"] for r in xs) / len(xs)),
            "mean_steps": float(np.mean([r["steps"] for r in xs])),
            "mean_ee_peak": float(np.mean([r["ee_peak_from_start"] for r in xs])),
            "mean_force_steps": float(np.mean([r["force_on_steps"] for r in xs])),
            "description": xs[0]["description"],
        }

    baseline = summary.get("none|scale=0.0", {}).get("success_rate", 1.0)
    pain = []
    for k, v in summary.items():
        if k.startswith("none"):
            continue
        if v["success_rate"] < baseline - 1e-6:
            pain.append({"key": k, **v})

    report = {
        "mode": "osc_stock_absent_only",
        "n_per_cell": args.n,
        "horizon": args.horizon,
        "baseline_success_rate": baseline,
        "painpoint_candidates": pain,
        "painpoint_found": len(pain) > 0,
        "summary": summary,
        "rows": rows,
        "decision_rule": (
            "If painpoint_found, disturbance rejection is a real gap vs stock OSC; "
            "design model-based inner loop next. If not, increase scale or pivot."
        ),
    }
    out = ROOT / "results" / "bc_rnn_disturb_sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"painpoint_found": report["painpoint_found"], "summary": summary}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
