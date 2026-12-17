#!/usr/bin/env python3
"""Download open Aloha demo actions and save as chunks for the ID stack (CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from act_controls.act_chunks import ActChunkConfig, actions_to_chunks, load_episode_actions, save_chunks

OUT = ROOT / "results" / "aloha_ep0_right_chunks.npz"


def main() -> None:
    print("downloading lerobot/aloha_sim_transfer_cube_human (episode 0)...")
    actions = load_episode_actions(episode=0)
    print(f"actions shape={actions.shape}")
    chunks = actions_to_chunks(actions, ActChunkConfig(arm="right", horizon=16, stride=8))
    save_chunks(
        OUT,
        chunks,
        meta={
            "repo": "lerobot/aloha_sim_transfer_cube_human",
            "episode": 0,
            "arm": "right",
            "n_chunks": len(chunks),
            "horizon": 16,
        },
    )
    print(f"wrote {OUT}  n_chunks={len(chunks)}")


if __name__ == "__main__":
    main()
