"""Realistic EE disturbance scenarios for Lift (hypothesis: stock OSC fails under stress).

Forces are world-frame wrenches on the gripper body (N). Timing is phase-based
where possible so scenarios match real interruptions, not only fixed steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class DisturbScenario:
    """One named real-life-ish interruption."""

    name: str
    description: str  # human / portfolio one-liner
    force_N: tuple[float, float, float]
    # duration in control steps while active (20 Hz → 0.05 s each)
    duration_steps: int
    # phase: when to arm the disturb
    phase: str  # none | timed | approach | grasp | lift


# Force magnitudes to sweep (scale of `force_N` unit vector scenarios use)
FORCE_SCALES = (0.0, 10.0, 20.0, 35.0, 50.0)


def baseline_scenarios() -> list[DisturbScenario]:
    """Catalog of scenarios (unit-ish directions; scale applied at sweep time)."""
    return [
        DisturbScenario(
            name="none",
            description="No external wrench (clean lab lift).",
            force_N=(0.0, 0.0, 0.0),
            duration_steps=0,
            phase="none",
        ),
        DisturbScenario(
            name="bump_approach",
            description="Side bump while reaching (someone jostles the arm before grasp).",
            force_N=(1.0, 0.0, 0.0),  # +X; scaled later
            duration_steps=8,  # 0.4 s
            phase="approach",
        ),
        DisturbScenario(
            name="bump_grasp",
            description="Knock at grasp (table bump / cable tug as fingers close).",
            force_N=(0.0, 1.0, 0.0),
            duration_steps=8,
            phase="grasp",
        ),
        DisturbScenario(
            name="bump_lift",
            description="Downward shove during lift (payload bump / extra weight feel).",
            force_N=(0.0, 0.0, -1.0),
            duration_steps=10,  # 0.5 s
            phase="lift",
        ),
        DisturbScenario(
            name="sustained_side",
            description="Constant lateral load mid-episode (hose / cable drag).",
            force_N=(0.7, 0.7, 0.0),
            duration_steps=40,  # 2.0 s
            phase="timed",  # start at step 25
        ),
        DisturbScenario(
            name="impulse",
            description="Short hard hit on EE (tool collision impulse).",
            force_N=(0.0, 1.0, -0.5),
            duration_steps=2,  # 0.1 s
            phase="timed",  # start at step 30
        ),
    ]


def scale_scenario(sc: DisturbScenario, scale: float) -> DisturbScenario:
    if sc.name == "none" or scale <= 0:
        return sc
    f = np.asarray(sc.force_N, dtype=float)
    n = np.linalg.norm(f)
    if n < 1e-9:
        return sc
    f = (f / n) * float(scale)
    return DisturbScenario(
        name=sc.name,
        description=sc.description,
        force_N=(float(f[0]), float(f[1]), float(f[2])),
        duration_steps=sc.duration_steps,
        phase=sc.phase,
    )


def _cube_z(obs: dict) -> float:
    if "cube_pos" in obs:
        return float(obs["cube_pos"][2])
    obj = obs.get("object", obs.get("object-state"))
    return float(np.asarray(obj)[2])


def _grip_to_cube(obs: dict) -> np.ndarray:
    if "gripper_to_cube_pos" in obs:
        return np.asarray(obs["gripper_to_cube_pos"], dtype=float)
    # object-state last 3 often gripper_to_cube
    obj = np.asarray(obs.get("object", obs.get("object-state")), dtype=float)
    return obj[-3:]


def _gripper_closing(obs: dict) -> bool:
    g = np.asarray(obs["robot0_gripper_qpos"], dtype=float)
    # Panda: fingers near 0 when closed-ish; open ~±0.02
    return float(np.mean(np.abs(g))) < 0.015


@dataclass
class DisturbRuntime:
    """Stateful applicator for one episode."""

    scenario: DisturbScenario
    timed_start: int = 25
    _active_left: int = 0
    _fired: bool = False
    _cube_z0: float | None = None
    _approach_armed: bool = False

    def on_reset(self, obs: dict) -> None:
        self._active_left = 0
        self._fired = False
        self._cube_z0 = _cube_z(obs)
        self._approach_armed = False

    def _should_start(self, step: int, obs: dict) -> bool:
        if self.scenario.phase == "none" or self._fired:
            return False
        if self.scenario.phase == "timed":
            return step >= self.timed_start
        if self.scenario.phase == "approach":
            d = float(np.linalg.norm(_grip_to_cube(obs)))
            # near cube but not yet grasping
            if 0.05 < d < 0.18 and not _gripper_closing(obs):
                self._approach_armed = True
            return self._approach_armed and d < 0.14
        if self.scenario.phase == "grasp":
            d = float(np.linalg.norm(_grip_to_cube(obs)))
            return d < 0.06 and _gripper_closing(obs)
        if self.scenario.phase == "lift":
            z0 = self._cube_z0 if self._cube_z0 is not None else _cube_z(obs)
            return _cube_z(obs) > z0 + 0.02
        return False

    def force_at(self, step: int, obs: dict) -> np.ndarray | None:
        """Return world force this step, or None to clear."""
        if self.scenario.name == "none":
            return None
        if self._active_left > 0:
            self._active_left -= 1
            return np.asarray(self.scenario.force_N, dtype=float)
        if self._should_start(step, obs):
            self._fired = True
            self._active_left = max(self.scenario.duration_steps - 1, 0)
            return np.asarray(self.scenario.force_N, dtype=float)
        return None


def apply_force_or_clear(env, force: np.ndarray | None) -> None:
    from act_controls.franka_lift import apply_ee_force, clear_ee_force

    if force is None:
        clear_ee_force(env)
    else:
        apply_ee_force(env, force)
