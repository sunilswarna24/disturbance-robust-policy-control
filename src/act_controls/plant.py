"""MuJoCo 7-DoF arm plant."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

_ASSET = Path(__file__).resolve().parents[2] / "assets" / "arm7.xml"


class ArmPlant:
    def __init__(self, xml_path: Path | str | None = None):
        path = Path(xml_path) if xml_path else _ASSET
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.nq = self.model.nq
        self.nv = self.model.nv
        self.dt = float(self.model.opt.timestep)
        self._ee = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee")

    def reset(self, q0: np.ndarray | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        if q0 is not None:
            self.data.qpos[: self.nq] = q0
        mujoco.mj_forward(self.model, self.data)
        return self.qpos()

    def qpos(self) -> np.ndarray:
        return self.data.qpos[: self.nq].copy()

    def qvel(self) -> np.ndarray:
        return self.data.qvel[: self.nv].copy()

    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._ee].copy()

    def step(self, tau: np.ndarray) -> None:
        self.data.ctrl[: self.nv] = tau
        mujoco.mj_step(self.model, self.data)

    def apply_ee_force(self, force_world: np.ndarray) -> None:
        """External wrench on the EE body for disturbance trials."""
        bid = self.model.site_bodyid[self._ee]
        self.data.xfrc_applied[bid, :3] = force_world
        self.data.xfrc_applied[bid, 3:] = 0.0

    def clear_ee_force(self) -> None:
        bid = self.model.site_bodyid[self._ee]
        self.data.xfrc_applied[bid] = 0.0
