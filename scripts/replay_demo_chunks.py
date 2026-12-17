#!/usr/bin/env python3
"""Replay open Aloha demo chunks through PD / ID / ID+gate on arm7 (CPU)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from act_controls.bridge import BridgeConfig, PolicyBridge
from act_controls.controller import ControllerMode, ModelBasedController
from act_controls.gate import AuthorityGate, GateConfig
from act_controls.limits import TorqueLimiter
from act_controls.plant import ArmPlant
from act_controls.act_chunks import load_chunks

DEFAULT_CHUNKS = ROOT / "results" / "aloha_ep0_right_chunks.npz"
OUT = ROOT / "results"


def run(mode: ControllerMode, use_gate: bool, chunks: np.ndarray) -> dict:
    plant = ArmPlant()
    # Warm-start near first demo pose (ignore gripper scale quirks — clamp).
    q0 = np.clip(chunks[0, 0], -2.5, 2.5)
    plant.reset(q0)

    bridge = PolicyBridge(BridgeConfig(dim=7, policy_hz=20.0, control_hz=1.0 / plant.dt))
    bridge.reset(q0)
    ctrl = ModelBasedController(plant.model, plant.data, mode=mode)
    gate = AuthorityGate(7, GateConfig(enabled=use_gate))
    gate.reset(q0)
    limiter = TorqueLimiter(7)
    limiter.reset()

    # Play chunks sequentially; each chunk lasts horizon / policy_hz seconds.
    horizon = chunks.shape[1]
    policy_dt = 1.0 / bridge.cfg.policy_hz
    chunk_time = horizon * policy_dt
    duration = len(chunks) * chunk_time
    n = int(duration / plant.dt)

    t = np.zeros(n)
    e_norm = np.zeros(n)
    tau_norm = np.zeros(n)
    alpha = np.ones(n)
    tau_fb_prev = np.zeros(7)

    chunk_i = 0
    bridge.push_chunk(chunks[0], 0.0)
    next_chunk_t = chunk_time

    disturb_t0 = 0.45 * duration
    for i in range(n):
        ti = i * plant.dt
        if ti + 1e-12 >= next_chunk_t and chunk_i + 1 < len(chunks):
            chunk_i += 1
            bridge.push_chunk(chunks[chunk_i], ti)
            next_chunk_t += chunk_time

        q, qd = plant.qpos(), plant.qvel()
        q_pol, qd_pol, qdd_pol = bridge.reference(ti)
        e = q_pol - q
        q_des, qd_des, qdd_des, a = gate.update(e, tau_fb_prev, q_pol, qd_pol, qdd_pol, plant.dt)
        tau, tau_fb = ctrl.torque(q, qd, q_des, qd_des, qdd_des)
        tau_fb_prev = tau_fb
        tau = limiter.apply(tau, plant.dt)

        if disturb_t0 <= ti < disturb_t0 + 0.25:
            plant.apply_ee_force(np.array([28.0, 0.0, -12.0]))
        else:
            plant.clear_ee_force()
        plant.step(tau)

        t[i] = ti
        e_norm[i] = float(np.linalg.norm(e))
        tau_norm[i] = float(np.linalg.norm(tau))
        alpha[i] = a

    return {
        "name": f"{mode.value}{'_gate' if use_gate else ''}",
        "track_rmse": float(np.sqrt(np.mean(e_norm**2))),
        "tau_rms": float(np.sqrt(np.mean(tau_norm**2))),
        "alpha_mean": float(np.mean(alpha)),
        "t": t,
        "e_norm": e_norm,
        "tau_norm": tau_norm,
        "alpha": alpha,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    p.add_argument("--out-prefix", default="demo_chunk_ablation")
    p.add_argument("--title", default="Open Aloha demo chunks → arm7 ID stack")
    args = p.parse_args()

    if not args.chunks.exists():
        raise SystemExit(f"missing {args.chunks} — run fetch_demo_chunks.py or Colab ACT dump first")
    chunks, meta = load_chunks(args.chunks)
    print(f"loaded chunks {chunks.shape} meta={meta}")

    cases = [
        (ControllerMode.PD, False),
        (ControllerMode.ID_PD, False),
        (ControllerMode.ID_PD, True),
    ]
    rows = []
    series = []
    for mode, g in cases:
        r = run(mode, g, chunks)
        series.append(r)
        rows.append({k: r[k] for k in ("name", "track_rmse", "tau_rms", "alpha_mean")})
        print(
            f"{r['name']:12s}  track_rmse={r['track_rmse']:.4f}  "
            f"tau_rms={r['tau_rms']:.3f}  alpha_mean={r['alpha_mean']:.3f}"
        )

    json_path = OUT / f"{args.out_prefix}.json"
    png_path = OUT / f"{args.out_prefix}.png"
    json_path.write_text(json.dumps(rows, indent=2))
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for r in series:
        axes[0].plot(r["t"], r["e_norm"], label=r["name"], lw=1.0)
        axes[1].plot(r["t"], r["tau_norm"], label=r["name"], lw=1.0)
        axes[2].plot(r["t"], r["alpha"], label=r["name"], lw=1.0)
    for ax, ylab in zip(axes, ["‖e‖ (rad)", "‖τ‖ (N·m)", "α"]):
        ax.set_ylabel(ylab)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("t (s)")
    fig.suptitle(args.title)
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    print(f"wrote {json_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
