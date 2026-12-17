"""Open Aloha action trajectories as chunk streams — CPU, no GPU."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ActChunkConfig:
    """Map Aloha 14-D actions → 7-DoF stream for ``arm7`` (one arm)."""

    horizon: int = 16
    stride: int = 8
    arm: str = "right"  # "left" | "right"


def _arm_slice(arm: str) -> slice:
    if arm == "left":
        return slice(0, 7)
    if arm == "right":
        return slice(7, 14)
    raise ValueError(arm)


def load_episode_actions(
    repo_id: str = "lerobot/aloha_sim_transfer_cube_human",
    episode: int = 0,
) -> np.ndarray:
    """Return ``(T, 14)`` actions from the open demo dataset."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, split="train")
    rows = [r for r in ds if int(np.asarray(r["episode_index"]).reshape(-1)[0]) == episode]
    if not rows:
        raise RuntimeError(f"no frames for episode={episode} in {repo_id}")
    return np.stack([np.asarray(r["action"], dtype=np.float64).reshape(-1) for r in rows])


def actions_to_chunks(actions: np.ndarray, cfg: ActChunkConfig | None = None) -> list[np.ndarray]:
    cfg = cfg or ActChunkConfig()
    seq = actions[:, _arm_slice(cfg.arm)]
    chunks: list[np.ndarray] = []
    t = 0
    while t < len(seq):
        chunk = seq[t : t + cfg.horizon]
        if len(chunk) == 0:
            break
        if len(chunk) < cfg.horizon:
            chunk = np.concatenate(
                [chunk, np.repeat(chunk[-1:], cfg.horizon - len(chunk), axis=0)],
                axis=0,
            )
        chunks.append(chunk.astype(np.float64))
        t += max(cfg.stride, 1)
    return chunks


def save_chunks(path: Path | str, chunks: list[np.ndarray], meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, chunks=np.stack(chunks, axis=0))
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_chunks(path: Path | str) -> tuple[np.ndarray, dict]:
    path = Path(path)
    data = np.load(path)
    chunks = data["chunks"]  # (N, H, 7)
    meta = {}
    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    return chunks, meta
