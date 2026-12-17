#!/usr/bin/env python3
"""Run frozen ACT in AlohaTransferCube-v0 (stock vs PolicyBridge vs PolicyBridge+gate) and dump chunks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from act_controls.aloha_live import AlohaEvalConfig, run_aloha_ablation


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--stride", type=int, default=16)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args()

    cfg = AlohaEvalConfig(
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        stride=args.stride,
        horizon=args.horizon,
        seed=args.seed,
    )
    rows, chunks_path = run_aloha_ablation(cfg, out_dir=args.out_dir, device=args.device)
    for r in rows:
        print(
            f"{r['mode']:16s}  succ={r['success_rate']:.2f}  "
            f"rew={r['mean_max_reward']:.2f}  rmse={r['track_rmse']:.4f}  "
            f"jerk={r['cmd_jerk_rms']:.1f}  alpha={r['alpha_mean']:.3f}  "
            f"ms={r['infer_ms_mean']:.1f}"
        )
    print(f"wrote {args.out_dir / 'act_aloha_ablation.json'}")
    if chunks_path.exists():
        print(f"wrote {chunks_path}")


if __name__ == "__main__":
    main()
