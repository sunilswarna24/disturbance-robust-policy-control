"""Synthetic low-rate policy chunks (CPU stand-in for a frozen ACT stream)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChunkStreamConfig:
    dim: int = 7
    policy_hz: float = 20.0
    horizon: int = 16
    noise: float = 0.025  # rad — chunky policy jitter
    seed: int = 0


class SyntheticChunkPolicy:
    """Emits ACT-like chunks along a smooth joint path with discrete noise.

    Not a trained policy. Used to stress the bridge/ID/gate stack on CPU
    before wiring a frozen HF ACT checkpoint on Colab.
    """

    def __init__(self, cfg: ChunkStreamConfig | None = None):
        self.cfg = cfg or ChunkStreamConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self._amp = np.array([0.6, 0.5, 0.55, 0.7, 0.45, 0.5, 0.4])[: self.cfg.dim]
        self._freq = np.array([0.15, 0.12, 0.18, 0.10, 0.14, 0.11, 0.13])[: self.cfg.dim]
        self._phase = self.rng.uniform(0, 2 * np.pi, size=self.cfg.dim)

    def _q_smooth(self, t: float) -> np.ndarray:
        return self._amp * np.sin(2 * np.pi * self._freq * t + self._phase)

    def chunk_at(self, t: float) -> np.ndarray:
        dt = 1.0 / self.cfg.policy_hz
        rows = []
        for k in range(self.cfg.horizon):
            tk = t + k * dt
            q = self._q_smooth(tk)
            q = q + self.rng.normal(0.0, self.cfg.noise, size=self.cfg.dim)
            rows.append(q)
        return np.stack(rows, axis=0)
