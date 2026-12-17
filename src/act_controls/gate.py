"""Residual / effort authority gate between policy reference and safe hold."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GateConfig:
    """Soft gate: α → 0 when tracking residual or feedback effort spikes.

    α = clip( exp(-0.5 ((‖e‖/σ_e)² + (‖τ_fb‖/σ_τ)²))  smoothed )
    """

    sigma_e: float = 0.85  # rad — room for healthy chunk noise
    sigma_tau: float = 40.0  # N·m — gate on spikes, not nominal PD
    alpha_min: float = 0.15
    slew: float = 6.0  # 1/s
    enabled: bool = True
    w_tau: float = 0.35  # down-weight effort vs tracking in the exponent


class AuthorityGate:
    """Scale policy command authority from residual energy.

    When the inner loop is fighting hard (large e or τ_fb), α drops and the
    reference blends toward a safe hold — same shape as supervisory scaling
    of a learned outer signal over an analytic inner loop.
    """

    def __init__(self, dim: int, cfg: GateConfig | None = None):
        self.dim = dim
        self.cfg = cfg or GateConfig()
        self.alpha = 1.0
        self._q_safe = np.zeros(dim)

    def reset(self, q0: np.ndarray) -> None:
        self.alpha = 1.0
        self._q_safe = np.asarray(q0, float).copy()

    def update(
        self,
        e: np.ndarray,
        tau_fb: np.ndarray,
        q_pol: np.ndarray,
        qd_pol: np.ndarray,
        qdd_pol: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return gated ``(q_des, qd_des, qdd_des, alpha)``."""
        if not self.cfg.enabled:
            self._q_safe = q_pol.copy()
            self.alpha = 1.0
            return q_pol, qd_pol, qdd_pol, 1.0

        ne = float(np.linalg.norm(e) / max(self.cfg.sigma_e, 1e-6))
        nt = float(np.linalg.norm(tau_fb) / max(self.cfg.sigma_tau, 1e-6))
        target = float(np.exp(-0.5 * (ne * ne + self.cfg.w_tau * nt * nt)))
        target = float(np.clip(target, self.cfg.alpha_min, 1.0))

        max_step = self.cfg.slew * dt
        self.alpha += float(np.clip(target - self.alpha, -max_step, max_step))

        a = self.alpha
        q = a * q_pol + (1.0 - a) * self._q_safe
        qd = a * qd_pol
        qdd = a * qdd_pol
        # Slow drift of safe hold toward policy when healthy.
        self._q_safe = (1.0 - 0.02 * a) * self._q_safe + 0.02 * a * q_pol
        return q, qd, qdd, a
