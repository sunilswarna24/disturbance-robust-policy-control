"""Phase B: frozen BC-RNN under disturbances and model uncertainty.

Three-arm fair comparison (identical frozen BC-RNN, identical per-episode cube seeds):
  1. osc_stock     - robosuite OSC_POSE (absent baseline)
  2. ours_baseline - TaskImpedanceController (dob_enable=False)
  3. ours_dob      - TaskImpedanceController + 500 Hz Momentum DOB (dob_enable=True)

Writes:
  - results/bc_rnn_phase_b.json
  - results/bc_rnn_phase_b_summary.png
  - results/gif_<case>_osc_vs_dob.gif (optional, --record-gif)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from policy_to_torque.disturbance import (
    DisturbRuntime,
    StressCase,
    apply_force_or_clear,
    apply_uncertainty,
    combine_forces,
    phase_b_cases,
)
from policy_to_torque.franka_lift import check_success, make_lift, policy_obs_from_env
from policy_to_torque.task_impedance import TaskImpedanceConfig, TaskImpedanceController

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


def _roll_episode(
    policy,
    mode: str,
    case: StressCase,
    horizon: int,
    seed: int,
    cfg: TaskImpedanceConfig,
    *,
    record_frames: bool = False,
) -> tuple[dict, list[np.ndarray]]:
    ctrl_type = "OSC_POSE" if mode == "osc_stock" else "JOINT_TORQUE"
    env = make_lift(
        ctrl_type,
        control_freq=20,
        horizon=horizon,
        ignore_done=True,
        has_offscreen_renderer=record_frames,
    )
    np.random.seed(seed)
    policy.start_episode()
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    f_const = apply_uncertainty(env, case.uncertainty)
    rt = DisturbRuntime(case.scenario, timed_start=case.timed_start)
    rt.on_reset(obs)

    ctrl = None
    if mode != "osc_stock":
        c_cfg = TaskImpedanceConfig(
            kp_pos=cfg.kp_pos,
            kp_ori=cfg.kp_ori,
            damping_ratio=cfg.damping_ratio,
            nullspace_kp=cfg.nullspace_kp,
            tau_max=cfg.tau_max,
            dob_enable=(mode == "ours_dob"),
            dob_gain=cfg.dob_gain,
            dob_beta=cfg.dob_beta,
            dob_max_tau=cfg.dob_max_tau,
            dob_act_frac=cfg.dob_act_frac,
        )
        ctrl = TaskImpedanceController(c_cfg)
        ctrl.reset(env)

    ok = False
    steps = 0
    force_steps = 0
    e_means: list[float] = []
    e_maxs: list[float] = []
    r_means: list[float] = []
    tau_maxs: list[float] = []
    sat_fracs: list[float] = []
    frames: list[np.ndarray] = []

    for steps in range(horizon):
        f_dyn = rt.force_at(steps, obs)
        f_tot = combine_forces(f_const, f_dyn)
        apply_force_or_clear(env, f_tot)
        if f_tot is not None:
            force_steps += 1

        act = np.asarray(policy(policy_obs_from_env(obs)), dtype=float)
        if mode == "osc_stock":
            step = env.step(act)
            obs = step[0] if isinstance(step, tuple) else step
        else:
            info = ctrl.step(env, act)
            obs = info["obs"]
            e_means.append(float(info["mean_e_p"]))
            e_maxs.append(float(info["max_e_p"]))
            r_means.append(float(info["mean_r_norm"]))
            tau_maxs.append(float(info["max_tau"]))
            sat_fracs.append(float(info["sat_frac"]))

        if record_frames and (steps % 2 == 0 or steps < 60):
            try:
                frame = env.sim.render(width=320, height=240, camera_name="frontview")
                frames.append(np.flipud(frame))
            except Exception:
                record_frames = False

        ok = check_success(env)
        if ok:
            # Capture a few post-success hold frames for GIF clarity
            if record_frames:
                for _ in range(8):
                    try:
                        frame = env.sim.render(width=320, height=240, camera_name="frontview")
                        frames.append(np.flipud(frame))
                    except Exception:
                        break
            break

    apply_force_or_clear(env, None)
    env.close()

    row = {
        "case": case.name,
        "mode": mode,
        "seed": seed,
        "success": bool(ok),
        "steps": int(steps + 1),
        "force_steps": int(force_steps),
        "mean_e_p": float(np.mean(e_means)) if e_means else None,
        "max_e_p": float(np.max(e_maxs)) if e_maxs else None,
        "mean_r_norm": float(np.mean(r_means)) if r_means else None,
        "max_tau": float(np.max(tau_maxs)) if tau_maxs else None,
        "sat_frac": float(np.mean(sat_fracs)) if sat_fracs else None,
    }
    return row, frames


def _save_side_by_side_gif(
    frames_left: list[np.ndarray],
    frames_right: list[np.ndarray],
    label_left: str,
    label_right: str,
    out_path: Path,
    fps: int = 15,
) -> bool:
    if not frames_left or not frames_right:
        return False
    try:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw
    except ImportError:
        return False

    n = max(len(frames_left), len(frames_right))
    n = min(n, 160)  # keep GIF compact (~10 s max)
    combined = []
    for i in range(n):
        fl = frames_left[min(i, len(frames_left) - 1)]
        fr = frames_right[min(i, len(frames_right) - 1)]
        img = np.concatenate([fl, fr], axis=1)
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        draw.rectangle([0, 0, 320, 24], fill=(18, 18, 22))
        draw.rectangle([320, 0, 640, 24], fill=(18, 18, 22))
        draw.text((8, 6), label_left, fill=(255, 190, 120))
        draw.text((328, 6), label_right, fill=(130, 235, 170))
        combined.append(np.asarray(pil))
    imageio.mimsave(str(out_path), combined, fps=fps, loop=0)
    return True


def _plot_summary(case_names: list[str], summary: dict, modes: list[str], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=150)
    x = np.arange(len(case_names))
    colors = {
        "osc_stock": "#6b7280",
        "ours_baseline": "#d97706",
        "ours_dob": "#0f766e",
    }
    labels = {
        "osc_stock": "Stock OSC",
        "ours_baseline": "Impedance (no DOB)",
        "ours_dob": "Impedance + 500 Hz DOB",
    }
    pretty = {
        "clean": "Clean",
        "sustained_drag_45N": "45 N Drag",
        "bump_approach_50N": "50 N Bump",
        "unmodeled_payload_3p5kg": "3.5 kg Payload",
        "joint_friction_10Nm": "10 N·m Friction",
    }
    tick_labels = [pretty.get(c, c) for c in case_names]
    w = 0.27 if len(modes) == 3 else 0.35
    offsets = np.linspace(-w * (len(modes) - 1) / 2.0, w * (len(modes) - 1) / 2.0, len(modes))

    ax = axes[0]
    for off, m in zip(offsets, modes):
        vals = [summary[c][m]["success_rate"] * 100.0 for c in case_names]
        bars = ax.bar(x + off, vals, w, label=labels.get(m, m), color=colors.get(m, "#2563eb"))
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 2.2,
                f"{int(round(v))}%",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#1f2937",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=9)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Frozen BC-RNN on Franka Lift: success under stress")
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    for off, m in zip(offsets, modes):
        vals = [summary[c][m]["mean_steps"] for c in case_names]
        ax2.bar(x + off, vals, w, label=labels.get(m, m), color=colors.get(m, "#2563eb"))
    ax2.set_xticks(x)
    ax2.set_xticklabels(tick_labels, fontsize=9)
    ax2.set_ylim(0, 440)
    ax2.set_ylabel("Mean steps (lower = faster lift; 400 = timeout)")
    ax2.set_title("Episode length across stress cases")
    ax2.grid(axis="y", alpha=0.3)

    handles, leg_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=len(modes),
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    fig.savefig(out_png)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=CKPT_DEFAULT)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--device", default="auto")
    p.add_argument("--cases", nargs="+", default=None, help="subset of Phase B case names")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["osc_stock", "ours_baseline", "ours_dob"],
        choices=["osc_stock", "ours_baseline", "ours_dob"],
    )
    p.add_argument("--dob-gain", type=float, default=40.0)
    p.add_argument("--dob-beta", type=float, default=0.90)
    p.add_argument("--dob-max-tau", type=float, default=40.0)
    p.add_argument("--record-gif", action="store_true")
    p.add_argument(
        "--gif-cases",
        nargs="+",
        default=["sustained_drag_45N", "unmodeled_payload_3p5kg"],
    )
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
        dob_gain=args.dob_gain,
        dob_beta=args.dob_beta,
        dob_max_tau=args.dob_max_tau,
    )
    cases = phase_b_cases()
    if args.cases:
        keep = set(args.cases)
        cases = [c for c in cases if c.name in keep]

    rows: list[dict] = []
    gif_written: list[str] = []
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    for case in cases:
        print(f"\n=== Case: {case.name} ({case.description}) ===")
        gif_store: dict[str, tuple[dict, list[np.ndarray]]] = {}
        for mode in args.modes:
            for ep in range(args.n):
                seed = 1000 + ep
                want_gif = (
                    args.record_gif
                    and ep == 0
                    and case.name in set(args.gif_cases)
                    and mode in ("osc_stock", "ours_dob")
                )
                row, frames = _roll_episode(
                    policy,
                    mode,
                    case,
                    args.horizon,
                    seed,
                    cfg,
                    record_frames=want_gif,
                )
                row["ep"] = ep
                rows.append(row)
                if want_gif and frames:
                    gif_store[mode] = (row, frames)
                extra = ""
                if row["mean_e_p"] is not None:
                    extra = (
                        f" e_p={row['mean_e_p']*1000:.1f}mm"
                        f" r={row['mean_r_norm']:.1f}Nm"
                        f" tau_max={row['max_tau']:.1f}"
                        f" sat={row['sat_frac']:.3f}"
                    )
                print(
                    f"  {mode:14s} ep{ep} seed={seed} "
                    f"success={str(row['success']):5s} steps={row['steps']:3d}{extra}"
                )

        if "osc_stock" in gif_store and "ours_dob" in gif_store:
            r_l, f_l = gif_store["osc_stock"]
            r_r, f_r = gif_store["ours_dob"]
            tag_l = f"Stock OSC ({'PASS' if r_l['success'] else 'FAIL'}, {r_l['steps']} st)"
            tag_r = f"Impedance + DOB ({'PASS' if r_r['success'] else 'FAIL'}, {r_r['steps']} st)"
            gif_path = out_dir / f"gif_{case.name}_osc_vs_dob.gif"
            if _save_side_by_side_gif(f_l, f_r, tag_l, tag_r, gif_path):
                gif_written.append(gif_path.name)
                print(f"  wrote {gif_path}")

    summary: dict[str, dict[str, dict]] = {}
    for case in cases:
        summary[case.name] = {}
        for mode in args.modes:
            xs = [r for r in rows if r["case"] == case.name and r["mode"] == mode]
            e_vals = [r["mean_e_p"] for r in xs if r["mean_e_p"] is not None]
            r_vals = [r["mean_r_norm"] for r in xs if r["mean_r_norm"] is not None]
            t_vals = [r["max_tau"] for r in xs if r["max_tau"] is not None]
            s_vals = [r["sat_frac"] for r in xs if r["sat_frac"] is not None]
            summary[case.name][mode] = {
                "n": len(xs),
                "success_rate": float(sum(r["success"] for r in xs) / max(len(xs), 1)),
                "mean_steps": float(np.mean([r["steps"] for r in xs])) if xs else None,
                "mean_e_p_mm": float(np.mean(e_vals) * 1000.0) if e_vals else None,
                "mean_r_norm_Nm": float(np.mean(r_vals)) if r_vals else None,
                "max_tau_Nm": float(np.max(t_vals)) if t_vals else None,
                "mean_sat_frac": float(np.mean(s_vals)) if s_vals else None,
            }

    report = {
        "n": args.n,
        "horizon": args.horizon,
        "modes": args.modes,
        "dob_config": {
            "gain": args.dob_gain,
            "beta": args.dob_beta,
            "max_tau": args.dob_max_tau,
        },
        "gifs": gif_written,
        "summary": summary,
        "rows": rows,
    }
    out_json = out_dir / "bc_rnn_phase_b.json"
    out_json.write_text(json.dumps(report, indent=2))
    out_png = out_dir / "bc_rnn_phase_b_summary.png"
    _plot_summary([c.name for c in cases], summary, args.modes, out_png)

    print("\n=== Phase B Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_json}")
    print(f"wrote {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
