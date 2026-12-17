"""Tracking / effort metrics for absent vs present ablations (no env IO)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class TrackStats:
    q_rmse: float
    q_peak: float
    ee_rmse: float
    ee_peak: float
    tau_rms: float
    tau_peak: float

    def as_dict(self) -> dict:
        return asdict(self)


def track_stats(
    q: np.ndarray,
    q_des: np.ndarray,
    ee: np.ndarray | None = None,
    ee_des: np.ndarray | None = None,
    tau: np.ndarray | None = None,
) -> TrackStats:
    """``q`` / ``ee`` / ``tau`` shaped (T, D)."""
    e = np.asarray(q_des, dtype=float) - np.asarray(q, dtype=float)
    q_rmse = float(np.sqrt(np.mean(e**2)))
    q_peak = float(np.max(np.linalg.norm(e, axis=-1))) if e.ndim == 2 else float(np.max(np.abs(e)))

    if ee is not None and ee_des is not None:
        ee_e = np.asarray(ee_des, dtype=float) - np.asarray(ee, dtype=float)
        ee_rmse = float(np.sqrt(np.mean(ee_e**2)))
        ee_peak = float(np.max(np.linalg.norm(ee_e, axis=-1)))
    else:
        ee_rmse = float("nan")
        ee_peak = float("nan")

    if tau is not None:
        t = np.asarray(tau, dtype=float)
        tau_rms = float(np.sqrt(np.mean(t**2)))
        tau_peak = float(np.max(np.abs(t)))
    else:
        tau_rms = float("nan")
        tau_peak = float("nan")

    return TrackStats(
        q_rmse=q_rmse,
        q_peak=q_peak,
        ee_rmse=ee_rmse,
        ee_peak=ee_peak,
        tau_rms=tau_rms,
        tau_peak=tau_peak,
    )
