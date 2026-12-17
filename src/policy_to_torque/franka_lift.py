"""Franka Lift environment factories and live MuJoCo state helpers (robosuite 1.4 and 1.5).

Two command layers on the same Panda Lift task:
  - OSC_POSE: stock robosuite operational-space baseline
  - JOINT_TORQUE: direct joint-torque plant (built-in compensation disabled or detected)
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np


def robosuite_major() -> int:
    import robosuite as suite

    return int(str(suite.__version__).split(".")[0]) * 10 + int(
        str(suite.__version__).split(".")[1]
    )  # e.g. 1.4 -> 14, 1.5 -> 15


def _is_v15_plus() -> bool:
    try:
        from robosuite import load_composite_controller_config  # noqa: F401

        return True
    except Exception:
        return False


def _cfg_v15(arm_type: str) -> dict:
    from robosuite import load_composite_controller_config
    from robosuite.controllers import load_part_controller_config

    cfg = load_composite_controller_config(controller="BASIC", robot="Panda")
    cfg = copy.deepcopy(cfg)
    if arm_type == "OSC_POSE":
        return cfg
    if arm_type != "JOINT_TORQUE":
        raise ValueError(arm_type)
    part = load_part_controller_config(default_controller="JOINT_TORQUE")
    part["input_min"] = -150.0
    part["input_max"] = 150.0
    part["output_min"] = -150.0
    part["output_max"] = 150.0
    part["torque_limits"] = [-150.0, 150.0]
    part["use_torque_compensation"] = False
    grip = cfg["body_parts"].get("right", {}).get("gripper")
    part["gripper"] = grip if grip is not None else {"type": "GRIP"}
    cfg["body_parts"]["right"] = part
    return cfg


def _cfg_v14(arm_type: str) -> dict:
    from robosuite.controllers import load_controller_config

    cfg = load_controller_config(default_controller=arm_type)
    cfg = copy.deepcopy(cfg)
    if arm_type == "JOINT_TORQUE":
        cfg["input_min"] = -150.0
        cfg["input_max"] = 150.0
        cfg["output_min"] = -150.0
        cfg["output_max"] = 150.0
        cfg["torque_limits"] = [-150.0, 150.0]
        # 1.4 ignores this and adds torque_compensation internally; handled by plant_adds_torque_compensation()
        cfg["use_torque_compensation"] = False
    return cfg


def make_lift(
    controller: str = "OSC_POSE",
    *,
    control_freq: int = 20,
    horizon: int = 400,
    use_object_obs: bool = True,
    reward_shaping: bool = False,
    has_renderer: bool = False,
    has_offscreen_renderer: bool = False,
    ignore_done: bool = True,
    **kwargs: Any,
):
    """Build Panda Lift. ``controller`` is OSC_POSE or JOINT_TORQUE."""
    import robosuite as suite

    cfg = _cfg_v15(controller) if _is_v15_plus() else _cfg_v14(controller)
    return suite.make(
        "Lift",
        robots="Panda",
        controller_configs=cfg,
        has_renderer=has_renderer,
        has_offscreen_renderer=has_offscreen_renderer,
        use_camera_obs=False,
        use_object_obs=use_object_obs,
        control_freq=control_freq,
        horizon=horizon,
        ignore_done=ignore_done,
        reward_shaping=reward_shaping,
        **kwargs,
    )


def _arm_controller(env):
    robot = env.robots[0]
    if hasattr(robot, "composite_controller"):
        parts = robot.composite_controller.part_controllers
        if "right" in parts:
            return parts["right"]
        return next(iter(parts.values()))
    return robot.controller


def obs_summary(obs: dict) -> dict[str, tuple[int, ...]]:
    out: dict[str, tuple[int, ...]] = {}
    for k, v in obs.items():
        a = np.asarray(v)
        out[k] = tuple(a.shape)
    return out


def qpos_indices(env) -> np.ndarray:
    arm = _arm_controller(env)
    idx = getattr(arm, "qpos_index", None)
    return np.asarray(arm.joint_index if idx is None else idx, dtype=int).copy()


def qvel_indices(env) -> np.ndarray:
    arm = _arm_controller(env)
    idx = getattr(arm, "qvel_index", None)
    return np.asarray(arm.joint_index if idx is None else idx, dtype=int).copy()


def joint_state(env) -> tuple[np.ndarray, np.ndarray]:
    """Live arm joint positions and velocities directly from MuJoCo data."""
    q = np.asarray(env.sim.data.qpos[qpos_indices(env)], dtype=float).copy()
    qd = np.asarray(env.sim.data.qvel[qvel_indices(env)], dtype=float).copy()
    return q, qd


def ee_pos(env) -> np.ndarray:
    """Live EE site position directly from MuJoCo data."""
    sid = int(env.sim.model.site_name2id(ee_site_name(env)))
    return np.asarray(env.sim.data.site_xpos[sid], dtype=float).copy()


def joint_indices(env) -> np.ndarray:
    return qvel_indices(env)


def plant_adds_torque_compensation(env) -> bool:
    """True when the robosuite arm controller adds qfrc_bias internally."""
    arm = _arm_controller(env)
    if hasattr(arm, "use_torque_compensation"):
        return bool(arm.use_torque_compensation)
    import inspect

    try:
        src = inspect.getsource(type(arm).run_controller)
        return "torque_compensation" in src
    except Exception:
        return True


def ee_site_name(env) -> str:
    arm = _arm_controller(env)
    name = getattr(arm, "ref_name", None) or getattr(arm, "eef_name", None)
    if isinstance(name, (list, tuple)):
        name = name[0]
    return str(name)


def ee_body_id(env) -> int:
    sid = int(env.sim.model.site_name2id(ee_site_name(env)))
    return int(env.sim.model.site_bodyid[sid])


def apply_ee_force(env, force_world: np.ndarray) -> None:
    bid = ee_body_id(env)
    env.sim.data.xfrc_applied[bid, :3] = np.asarray(force_world, dtype=float)
    env.sim.data.xfrc_applied[bid, 3:] = 0.0


def clear_ee_force(env) -> None:
    bid = ee_body_id(env)
    env.sim.data.xfrc_applied[bid] = 0.0


def policy_obs_from_env(obs: dict) -> dict:
    """Map env obs → robomimic Lift low-dim keys."""
    obj = obs["object"] if "object" in obs else obs["object-state"]
    return {
        "robot0_eef_pos": np.asarray(obs["robot0_eef_pos"], dtype=float),
        "robot0_eef_quat": np.asarray(obs["robot0_eef_quat"], dtype=float),
        "robot0_gripper_qpos": np.asarray(obs["robot0_gripper_qpos"], dtype=float),
        "object": np.asarray(obj, dtype=float),
    }


def check_success(env) -> bool:
    if hasattr(env, "_check_success"):
        return bool(env._check_success())
    if hasattr(env, "is_success"):
        r = env.is_success()
        return bool(r.get("task", False) if isinstance(r, dict) else r)
    return False
