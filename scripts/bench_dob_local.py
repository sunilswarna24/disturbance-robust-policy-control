"""Free local MuJoCo benchmark (no policy / zero Colab credits):
osc_stock vs ours_baseline vs ours_dob across all Phase B stress cases.

Drives Panda Lift with a closed-loop 20 Hz EE-delta reference policy (same
[-1, 1] action language as BC-RNN), measures EE tracking error and DOB torque
estimation accuracy, and writes a comparison plot + side-by-side GIF.
"""

from __future__ import annotations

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
from policy_to_torque.franka_lift import _arm_controller, ee_pos, make_lift
from policy_to_torque.task_impedance import (
    TaskImpedanceConfig,
    TaskImpedanceController,
    site_jacobian,
)


def _ref_trajectory(p0: np.ndarray, n_steps: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 3.0 s reach -> lower -> lift EE reference (20 Hz)."""
    refs = np.zeros((n_steps, 3), dtype=float)
    grips = np.full(n_steps, -1.0, dtype=float)
    p_low = p0 + np.array([0.08, 0.0, -0.14])
    p_high = p0 + np.array([0.08, 0.0, 0.04])
    for t in range(n_steps):
        if t < 20:
            s = t / 19.0
            refs[t] = (1.0 - s) * p0 + s * p_low
            grips[t] = -1.0
        elif t < 30:
            refs[t] = p_low
            grips[t] = 1.0
        elif t < 50:
            s = (t - 30) / 19.0
            refs[t] = (1.0 - s) * p_low + s * p_high
            grips[t] = 1.0
        else:
            refs[t] = p_high
            grips[t] = 1.0
    return refs, grips


def _roll_case(
    mode: str,
    case: StressCase,
    qpos0: np.ndarray,
    qvel0: np.ndarray,
    refs: np.ndarray,
    grips: np.ndarray,
    *,
    record_frames: bool = False,
) -> dict:
    ctrl_type = "OSC_POSE" if mode == "osc_stock" else "JOINT_TORQUE"
    env = make_lift(
        ctrl_type,
        control_freq=20,
        horizon=len(refs) + 20,
        ignore_done=True,
        has_offscreen_renderer=record_frames,
    )
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    env.sim.data.qpos[:] = qpos0
    env.sim.data.qvel[:] = qvel0
    env.sim.forward()

    f_const = apply_uncertainty(env, case.uncertainty)
    rt = DisturbRuntime(case.scenario, timed_start=case.timed_start)
    rt.on_reset(obs)

    ctrl = None
    if mode != "osc_stock":
        cfg = TaskImpedanceConfig(dob_enable=(mode == "ours_dob"))
        ctrl = TaskImpedanceController(cfg)
        ctrl.reset(env)
    else:
        _arm_controller(env).update_initial_joints(env.sim.data.qpos[:7].copy())

    errs = []
    r_est_norms = []
    true_ext_norms = []
    max_tau = 0.0
    sat_fracs = []
    frames = []

    for t in range(len(refs)):
        # For bump_approach in synthetic trajectory, trigger at step 12 if phase-based didn't fire
        if case.scenario.phase == "approach" and t == 12 and not rt._fired:
            rt._fired = True
            rt._active_left = max(case.scenario.duration_steps - 1, 0)
            f_dyn = np.asarray(case.scenario.force_N, dtype=float)
        else:
            f_dyn = rt.force_at(t, obs)

        f_tot = combine_forces(f_const, f_dyn)
        apply_force_or_clear(env, f_tot)

        p_curr = ee_pos(env)
        u_pos = np.clip((refs[t] - p_curr) / 0.05, -1.0, 1.0)
        act7 = np.array([u_pos[0], u_pos[1], u_pos[2], 0.0, 0.0, 0.0, grips[t]], dtype=float)

        if f_tot is not None:
            J = site_jacobian(env)
            true_tau_ext = J[:3].T @ f_tot
            true_ext_norms.append(float(np.linalg.norm(true_tau_ext)))
        else:
            true_ext_norms.append(0.0)

        if mode == "osc_stock":
            step = env.step(act7)
            obs = step[0] if isinstance(step, tuple) else step
            r_est_norms.append(0.0)
        else:
            info = ctrl.step(env, act7)
            obs = info["obs"]
            r_est_norms.append(float(info["mean_r_norm"]))
            max_tau = max(max_tau, float(info["max_tau"]))
            sat_fracs.append(float(info["sat_frac"]))

        p_after = ee_pos(env)
        errs.append(float(np.linalg.norm(refs[t] - p_after)))

        if record_frames:
            frame = env.sim.render(width=320, height=240, camera_name="frontview")
            # MuJoCo offscreen render is vertically flipped
            frames.append(np.flipud(frame))

    apply_force_or_clear(env, None)
    env.close()

    return {
        "mode": mode,
        "case": case.name,
        "mean_err_mm": float(np.mean(errs) * 1000.0),
        "max_err_mm": float(np.max(errs) * 1000.0),
        "final_err_mm": float(errs[-1] * 1000.0),
        "max_tau": float(max_tau),
        "sat_frac": float(np.mean(sat_fracs)) if sat_fracs else 0.0,
        "errs_mm": [e * 1000.0 for e in errs],
        "r_est_norms": r_est_norms,
        "true_ext_norms": true_ext_norms,
        "frames": frames,
    }


def _save_side_by_side_gif(
    frames_left: list[np.ndarray],
    frames_right: list[np.ndarray],
    label_left: str,
    label_right: str,
    out_path: Path,
    fps: int = 20,
) -> None:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    combined = []
    n = min(len(frames_left), len(frames_right))
    for i in range(n):
        img = np.concatenate([frames_left[i], frames_right[i]], axis=1)
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        # Clean dark header banners
        draw.rectangle([0, 0, 320, 24], fill=(20, 20, 24))
        draw.rectangle([320, 0, 640, 24], fill=(20, 20, 24))
        draw.text((8, 6), label_left, fill=(255, 190, 120))
        draw.text((328, 6), label_right, fill=(130, 235, 170))
        combined.append(np.asarray(pil))
    imageio.mimsave(str(out_path), combined, fps=fps, loop=0)


def main() -> int:
    env0 = make_lift("OSC_POSE", control_freq=20, horizon=100)
    env0.reset()
    qpos0 = env0.sim.data.qpos.copy()
    qvel0 = env0.sim.data.qvel.copy()
    p0 = ee_pos(env0)
    env0.close()

    refs, grips = _ref_trajectory(p0, n_steps=60)
    cases = phase_b_cases()
    modes = ("osc_stock", "ours_baseline", "ours_dob")

    results: dict[str, dict[str, dict]] = {}
    gif_frames: dict[str, list[np.ndarray]] = {}

    for case in cases:
        results[case.name] = {}
        for mode in modes:
            rec = case.name == "sustained_drag_45N" and mode in ("osc_stock", "ours_dob")
            r = _roll_case(mode, case, qpos0, qvel0, refs, grips, record_frames=rec)
            if rec:
                gif_frames[mode] = r.pop("frames")
            else:
                r.pop("frames", None)
            results[case.name][mode] = r
            print(
                f"{case.name:24s} {mode:14s} "
                f"mean_err={r['mean_err_mm']:5.1f} mm  max_err={r['max_err_mm']:5.1f} mm  "
                f"max_tau={r['max_tau']:5.1f} Nm  sat={r['sat_frac']:.3f}"
            )

    # Save JSON summary (without bulky per-step arrays for clean diffing)
    summary_rows = []
    for case in cases:
        row = {"case": case.name, "description": case.description}
        for mode in modes:
            r = results[case.name][mode]
            row[mode] = {
                "mean_err_mm": round(r["mean_err_mm"], 2),
                "max_err_mm": round(r["max_err_mm"], 2),
                "final_err_mm": round(r["final_err_mm"], 2),
                "max_tau": round(r["max_tau"], 2),
                "sat_frac": round(r["sat_frac"], 4),
            }
        osc_m = results[case.name]["osc_stock"]["mean_err_mm"]
        dob_m = results[case.name]["ours_dob"]["mean_err_mm"]
        row["dob_error_reduction_pct"] = round(
            100.0 * (osc_m - dob_m) / max(osc_m, 1e-6), 1
        )
        summary_rows.append(row)

    out_json = ROOT / "results" / "local_dob_benchmark.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"cases": summary_rows}, indent=2))
    print(f"\nwrote {out_json}")

    # 2-panel diagnostic plot
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=150)

    pretty = {
        "clean": "Clean",
        "sustained_drag_45N": "45 N Drag",
        "bump_approach_50N": "50 N Bump",
        "unmodeled_payload_3p5kg": "3.5 kg Payload",
        "joint_friction_10Nm": "10 N·m Friction",
    }

    # Left: mean EE error bar chart across all 5 cases
    ax = axes[0]
    names = [c.name for c in cases]
    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w, [results[n]["osc_stock"]["mean_err_mm"] for n in names], w, label="Stock OSC", color="#6b7280")
    ax.bar(x, [results[n]["ours_baseline"]["mean_err_mm"] for n in names], w, label="Impedance (no DOB)", color="#d97706")
    ax.bar(x + w, [results[n]["ours_dob"]["mean_err_mm"] for n in names], w, label="Impedance + 500 Hz DOB", color="#0f766e")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty.get(n, n) for n in names], fontsize=8.8)
    ax.set_ylim(0, 38)
    ax.set_ylabel("Mean EE tracking error (mm)")
    ax.set_title("Local Lift physics: EE tracking under stress")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper left", ncol=3, frameon=False)

    # Right: sustained_drag_45N time series (EE error + DOB residual vs true J^T F_ext)
    ax2 = axes[1]
    t_sec = np.arange(len(refs)) / 20.0
    drag = results["sustained_drag_45N"]
    ax2.plot(t_sec, drag["osc_stock"]["errs_mm"], label="Stock OSC err", color="#6b7280", lw=1.8)
    ax2.plot(t_sec, drag["ours_baseline"]["errs_mm"], "--", label="Impedance (no DOB)", color="#d97706", lw=1.5)
    ax2.plot(t_sec, drag["ours_dob"]["errs_mm"], label="Impedance + DOB", color="#0f766e", lw=2.1)
    ax2.axvspan(8 / 20.0, (8 + 45) / 20.0, color="#ef4444", alpha=0.08, label="45 N drag")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("EE tracking error (mm)")
    ax2.set_ylim(0, 56)
    ax2.set_title("45 N sustained drag: tracking + DOB estimate")
    ax2.grid(alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(t_sec, drag["ours_dob"]["true_ext_norms"], ":", color="#991b1b", lw=1.5, label=r"true $\|J^T F_{\mathrm{ext}}\|$")
    ax2_r.plot(t_sec, drag["ours_dob"]["r_est_norms"], "-.", color="#2563eb", lw=1.6, label=r"DOB $\|\hat{r}\|$")
    ax2_r.set_ylabel("External joint torque norm (N·m)")
    ax2_r.set_ylim(0, 52)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        lines1 + lines2,
        labels1 + labels2,
        fontsize=7.6,
        loc="upper center",
        ncol=3,
        frameon=False,
    )

    fig.tight_layout()
    out_png = ROOT / "results" / "local_dob_benchmark.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"wrote {out_png}")

    if "osc_stock" in gif_frames and "ours_dob" in gif_frames:
        out_gif = ROOT / "results" / "local_dob_vs_osc.gif"
        _save_side_by_side_gif(
            gif_frames["osc_stock"],
            gif_frames["ours_dob"],
            "Stock OSC (45 N drag)",
            "Ours + 500 Hz DOB (45 N drag)",
            out_gif,
        )
        print(f"wrote {out_gif}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
