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
    from policy_to_torque.franka_lift import apply_ee_force, clear_ee_force

    if force is None:
        clear_ee_force(env)
    else:
        apply_ee_force(env, force)


@dataclass(frozen=True)
class UncertaintyConfig:
    """Physically honest plant uncertainties unknown to qfrc_bias."""

    unmodeled_payload_kg: float = 0.0  # constant downward wrist load (-m*g)
    cube_mass_kg: float | None = None  # perturbed cube_main mass + inertia
    joint_friction_nm: float = 0.0  # added arm dof_frictionloss (N·m)
    joint_damping: float = 0.0  # added arm dof_damping (N·m·s/rad)

    def payload_force_world(self) -> np.ndarray | None:
        if self.unmodeled_payload_kg <= 0.0:
            return None
        return np.array([0.0, 0.0, -9.81 * float(self.unmodeled_payload_kg)], dtype=float)


@dataclass(frozen=True)
class StressCase:
    """One Phase B stress test combining external wrench + plant uncertainty."""

    name: str
    description: str
    scenario: DisturbScenario
    uncertainty: UncertaintyConfig = UncertaintyConfig()
    timed_start: int = 10


def apply_uncertainty(env, unc: UncertaintyConfig) -> np.ndarray | None:
    """Apply model uncertainties after env.reset(); return constant wrist wrench if any."""
    from policy_to_torque.franka_lift import _arm_controller, qvel_indices

    idxs = qvel_indices(env)
    model = env.sim.model
    arm = _arm_controller(env)
    if hasattr(arm, "actuator_max"):
        amax = np.abs(np.asarray(arm.actuator_max, dtype=float))
        joint_scale = np.minimum(1.0, amax / 40.0)
    else:
        joint_scale = np.ones(len(idxs), dtype=float)

    if unc.joint_friction_nm > 0.0:
        model.dof_frictionloss[idxs] = (
            model.dof_frictionloss[idxs] + float(unc.joint_friction_nm) * joint_scale
        )
    if unc.joint_damping > 0.0:
        model.dof_damping[idxs] = (
            model.dof_damping[idxs] + float(unc.joint_damping) * joint_scale
        )
    if unc.cube_mass_kg is not None and unc.cube_mass_kg > 0.0:
        for i in range(int(model.nbody)):
            name = model.body_id2name(i)
            if name and "cube" in name.lower():
                m0 = max(float(model.body_mass[i]), 1e-6)
                scale = float(unc.cube_mass_kg) / m0
                model.body_mass[i] = float(unc.cube_mass_kg)
                model.body_inertia[i] = model.body_inertia[i] * scale
                break
    env.sim.forward()
    return unc.payload_force_world()


def combine_forces(
    f_const: np.ndarray | None,
    f_dyn: np.ndarray | None,
) -> np.ndarray | None:
    if f_const is None and f_dyn is None:
        return None
    out = np.zeros(3, dtype=float)
    if f_const is not None:
        out = out + np.asarray(f_const, dtype=float)
    if f_dyn is not None:
        out = out + np.asarray(f_dyn, dtype=float)
    return out


def phase_b_cases() -> list[StressCase]:
    """Focused Phase B benchmark suite (4 distinct uncertainty/disturbance classes)."""
    none_sc = DisturbScenario("none", "No external wrench.", (0.0, 0.0, 0.0), 0, "none")
    return [
        StressCase(
            name="clean",
            description="Clean Lift (Phase A parity check; zero regression bar).",
            scenario=none_sc,
        ),
        StressCase(
            name="sustained_drag_45N",
            description="45 N sustained lateral cable/hose drag during reach, grasp, and lift.",
            scenario=scale_scenario(
                DisturbScenario(
                    "sustained_side",
                    "Constant lateral load (hose / cable drag).",
                    (0.7, 0.7, 0.0),
                    duration_steps=45,
                    phase="timed",
                ),
                45.0,
            ),
            timed_start=8,
        ),
        StressCase(
            name="bump_approach_50N",
            description="50 N side knock while reaching toward the cube.",
            scenario=scale_scenario(
                DisturbScenario(
                    "bump_approach",
                    "Side bump while reaching.",
                    (1.0, 0.0, 0.0),
                    duration_steps=10,
                    phase="approach",
                ),
                50.0,
            ),
        ),
        StressCase(
            name="unmodeled_payload_3p5kg",
            description="3.5 kg (~34.3 N) unmodeled wrist payload missing from gravity model.",
            scenario=none_sc,
            uncertainty=UncertaintyConfig(unmodeled_payload_kg=3.5),
        ),
        StressCase(
            name="joint_friction_10Nm",
            description="Unmodeled joint stiction (+10 N·m shoulder/elbow, +3 N·m wrist) and +3 N·m·s/rad damping.",
            scenario=none_sc,
            uncertainty=UncertaintyConfig(joint_friction_nm=10.0, joint_damping=3.0),
        ),
    ]
