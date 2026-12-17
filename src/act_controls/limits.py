"""Torque saturation and rate limiting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LimitConfig:
    tau_max: float = 40.0
    dtau_max: float = 800.0  # N·m/s


class TorqueLimiter:
    def __init__(self, dim: int, cfg: LimitConfig | None = None):
        self.cfg = cfg or LimitConfig()
        self._prev = np.zeros(dim)

    def reset(self, init_tau: np.ndarray | None = None) -> None:
        if init_tau is None:
            self._prev[:] = 0.0
        else:
            t0 = np.asarray(init_tau, dtype=float).reshape(-1)
            self._prev = np.clip(t0, -self.cfg.tau_max, self.cfg.tau_max).copy()

    def apply(self, tau: np.ndarray, dt: float) -> np.ndarray:
        t = np.asarray(tau, float)
        # Rate limit then magnitude clamp.
        max_step = self.cfg.dtau_max * dt
        delta = np.clip(t - self._prev, -max_step, max_step)
        out = np.clip(self._prev + delta, -self.cfg.tau_max, self.cfg.tau_max)
        self._prev = out.copy()
        return out
