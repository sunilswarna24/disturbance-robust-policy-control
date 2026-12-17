#!/usr/bin/env python3
"""CPU ablation: PD vs ID vs ID+gate, with mid-episode EE disturbance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from act_controls.controller import ControllerMode
from act_controls.rollout import RolloutConfig, run_rollout

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def main() -> None:
    cases = [
        ("pd", ControllerMode.PD, False),
        ("id", ControllerMode.ID_PD, False),
        ("id_gate", ControllerMode.ID_PD, True),
    ]
    rows = []
    series = {}

    for name, mode, use_gate in cases:
        cfg = RolloutConfig(mode=mode, gate=use_gate, seed=0)
        r = run_rollout(cfg)
        series[name] = r
        disturb = (r.t >= 3.0) & (r.t < 3.5)
        alpha_disturb_min = float(np.min(r.alpha[disturb])) if np.any(disturb) else 1.0
        e = np.linalg.norm(r.q_des - r.q, axis=1)
        e_disturb_peak = float(np.max(e[disturb])) if np.any(disturb) else 0.0
        rows.append(
            {
                "name": name,
                "mode": mode.value,
                "gate": use_gate,
                "track_rmse_rad": round(r.track_rmse, 5),
                "tau_rms": round(r.tau_rms, 4),
                "jerk_rms": round(r.jerk_rms, 2),
                "alpha_mean": round(r.alpha_mean, 4),
                "alpha_disturb_min": round(alpha_disturb_min, 4),
                "e_disturb_peak": round(e_disturb_peak, 4),
            }
        )
        print(
            f"{name:8s}  track_rmse={r.track_rmse:.4f}  "
            f"tau_rms={r.tau_rms:.3f}  e_dist_peak={e_disturb_peak:.3f}  "
            f"alpha_mean={r.alpha_mean:.3f}  alpha_dist_min={alpha_disturb_min:.3f}"
        )

    (OUT / "offline_ablation.json").write_text(json.dumps(rows, indent=2))

    # Tracking error norm
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for name, r in series.items():
        e = np.linalg.norm(r.q_des - r.q, axis=1)
        axes[0].plot(r.t, e, label=name, lw=1.2)
        axes[1].plot(r.t, np.linalg.norm(r.tau, axis=1), label=name, lw=1.0)
        axes[2].plot(r.t, r.alpha, label=name, lw=1.2)
    for ax, ylab in zip(axes, ["‖e‖ (rad)", "‖τ‖ (N·m)", "α"]):
        ax.set_ylabel(ylab)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[0].axvspan(3.0, 3.25, color="0.7", alpha=0.35, label="disturb")
    axes[-1].set_xlabel("t (s)")
    fig.suptitle("Offline ablation — synthetic chunks + EE disturbance @ 3 s")
    fig.tight_layout()
    fig.savefig(OUT / "offline_ablation.png", dpi=160)
    print(f"wrote {OUT / 'offline_ablation.json'}")
    print(f"wrote {OUT / 'offline_ablation.png'}")


if __name__ == "__main__":
    main()
