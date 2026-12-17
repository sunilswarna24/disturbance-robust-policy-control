"""Low-rate action chunks → high-rate joint references."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BridgeConfig:
    dim: int = 7
    policy_hz: float = 20.0
    control_hz: float = 1000.0
    max_step: float = 0.4


class PolicyBridge:
    """Hold / interpolate joint waypoints from an ACT-style chunk stream.

    A chunk is ``(H, dim)`` joint positions stamped at ``policy_hz``.
    ``reference(t)`` returns ``(q, qd, qdd)`` at the control clock.
    """

    def __init__(self, cfg: BridgeConfig | None = None):
        self.cfg = cfg or BridgeConfig()
        self._chunk: np.ndarray | None = None
        self._t0 = 0.0
        self._q = np.zeros(self.cfg.dim)
        self._qd = np.zeros(self.cfg.dim)
        self._ready = False

    @property
    def dt_p(self) -> float:
        return 1.0 / self.cfg.policy_hz

    @property
    def dt_c(self) -> float:
        return 1.0 / self.cfg.control_hz

    def reset(self, q0: np.ndarray | None = None) -> None:
        self._chunk = None
        self._t0 = 0.0
        self._q = np.zeros(self.cfg.dim) if q0 is None else np.asarray(q0, float).copy()
        self._qd = np.zeros(self.cfg.dim)
        self._ready = q0 is not None

    def push_chunk(self, chunk: np.ndarray, t: float) -> None:
        x = np.asarray(chunk, float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.cfg.dim:
            raise ValueError(f"expected dim={self.cfg.dim}, got {x.shape[1]}")
        if self._ready:
            d = x[0] - self._q
            n = float(np.linalg.norm(d))
            if n > self.cfg.max_step:
                x = x.copy()
                x[0] = self._q + d * (self.cfg.max_step / n)
        self._chunk = x
        self._t0 = float(t)

    def reference(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = self.cfg.dim
        if self._chunk is None:
            return self._q.copy(), np.zeros(d), np.zeros(d)

        tau = max(0.0, t - self._t0)
        f = tau / self.dt_p
        h = len(self._chunk)
        i = int(np.floor(f))
        if i >= h - 1:
            q = self._chunk[-1].copy()
            qd = np.zeros(d)
            qdd = np.zeros(d)
        else:
            a = f - i
            q0, q1 = self._chunk[i], self._chunk[i + 1]
            q = (1.0 - a) * q0 + a * q1
            qd = (q1 - q0) / self.dt_p
            if i + 2 < h:
                qdd = ((self._chunk[i + 2] - q1) / self.dt_p - qd) / self.dt_p
            else:
                qdd = np.zeros(d)

        if self._ready:
            qd_fd = (q - self._q) / self.dt_c
            qdd_fd = (qd_fd - self._qd) / self.dt_c
            qd = 0.5 * qd + 0.5 * qd_fd
            qdd = 0.5 * qdd + 0.5 * qdd_fd
            self._qd = qd_fd
        self._q = q.copy()
        self._ready = True
        return q, qd, qdd
