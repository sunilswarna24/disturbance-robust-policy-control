"""Live frozen ACT (LeRobot) → PolicyBridge → AuthorityGate for Aloha env ablations."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .act_chunks import save_chunks
from .bridge import BridgeConfig, PolicyBridge
from .gate import AuthorityGate, GateConfig


@dataclass(frozen=True)
class AlohaEvalConfig:
    policy_id: str = "lerobot/act_aloha_sim_transfer_cube_human"
    dataset_id: str = "lerobot/aloha_sim_transfer_cube_human"
    env_id: str = "gym_aloha/AlohaTransferCube-v0"
    n_episodes: int = 10
    max_steps: int = 400
    policy_hz: float = 50.0
    stride: int = 16
    horizon: int = 16
    seed: int = 0
    kp_proxy: float = 40.0
    max_step: float = 1.2


def obs_to_lerobot_batch(
    obs: dict[str, Any], device: str = "cpu", batched: bool = True
) -> dict[str, Any]:
    """Convert a ``gym_aloha`` ``pixels_agent_pos`` observation to a LeRobot dict."""
    import torch

    state = torch.as_tensor(obs["agent_pos"], dtype=torch.float32).reshape(-1)
    if batched:
        state = state.unsqueeze(0)
    batch: dict[str, Any] = {"observation.state": state.to(device)}
    pixels = obs.get("pixels", {})
    for cam, img in pixels.items():
        arr = np.asarray(img)
        if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            # HWC uint8 -> CHW float32 in [0, 1]
            t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0
        else:
            t = torch.as_tensor(arr, dtype=torch.float32)
        if batched:
            t = t.unsqueeze(0)
        batch[f"observation.images.{cam}"] = t.to(device)
    return batch


def _import_act_policy():
    for mod in (
        "lerobot.policies.act.modeling_act",
        "lerobot.policies.act",
        "lerobot.common.policies.act.modeling_act",
    ):
        try:
            m = __import__(mod, fromlist=["ACTPolicy"])
            return m.ACTPolicy
        except ImportError:
            continue
    raise ImportError("Could not import ACTPolicy from lerobot")


def _load_processors(policy: Any, policy_id: str, dataset_id: str, device: str):
    make_fn = None
    for mod in ("lerobot.policies.factory", "lerobot.policies"):
        try:
            m = __import__(mod, fromlist=["make_pre_post_processors"])
            make_fn = m.make_pre_post_processors
            break
        except (ImportError, AttributeError):
            continue
    if make_fn is None:
        return None, None

    try:
        return make_fn(
            policy.config,
            pretrained_path=policy_id,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
    except Exception:
        pass

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(dataset_id)
        return make_fn(policy.config, dataset_stats=meta.stats)
    except Exception:
        return None, None


class FrozenACTAdapter:
    """Version-tolerant wrapper around a frozen LeRobot ``ACTPolicy``."""

    def __init__(
        self,
        policy: Any,
        device: str = "cuda",
        preprocess: Any = None,
        postprocess: Any = None,
    ):
        self.policy = policy
        self.device = device
        self.preprocess = preprocess
        self.postprocess = postprocess

    @classmethod
    def from_pretrained(
        cls,
        policy_id: str = "lerobot/act_aloha_sim_transfer_cube_human",
        dataset_id: str = "lerobot/aloha_sim_transfer_cube_human",
        device: str = "cuda",
    ) -> "FrozenACTAdapter":
        act_cls = _import_act_policy()
        policy = act_cls.from_pretrained(policy_id)
        policy.to(device)
        policy.eval()
        preprocess, postprocess = _load_processors(policy, policy_id, dataset_id, device)
        return cls(policy, device=device, preprocess=preprocess, postprocess=postprocess)

    def reset(self) -> None:
        self.policy.reset()

    def _prepare(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self.preprocess is None:
            return obs_to_lerobot_batch(obs, device=self.device, batched=True)
        # Pass unbatched tensors to processor pipelines that include AddBatchDimensionProcessorStep,
        # then normalize batch dims so both old and new LeRobot pipelines yield (1, ...).
        batch = self.preprocess(obs_to_lerobot_batch(obs, device=self.device, batched=False))
        for k, v in list(batch.items()):
            if not hasattr(v, "ndim"):
                continue
            if k == "observation.state":
                if v.ndim == 1:
                    batch[k] = v.unsqueeze(0)
            elif k.startswith("observation.images."):
                if v.ndim == 3:
                    batch[k] = v.unsqueeze(0)
                elif v.ndim == 5 and v.shape[0] == 1:
                    batch[k] = v.squeeze(0)
        return batch

    def _unprocess(self, tensor: Any) -> np.ndarray:
        import torch

        if self.postprocess is not None:
            try:
                out = self.postprocess(tensor)
            except Exception:
                # Some processor pipelines expect 2-D (B, D) instead of (B, H, D).
                if tensor.ndim == 3:
                    b, h, d = tensor.shape
                    out = self.postprocess(tensor.reshape(b * h, d)).reshape(b, h, d)
                else:
                    raise
        else:
            out = tensor
        if isinstance(out, torch.Tensor):
            return out.detach().cpu().numpy()
        return np.asarray(out, dtype=np.float64)

    def select_action(self, obs: dict[str, Any]) -> np.ndarray:
        import torch

        batch = self._prepare(obs)
        with torch.no_grad():
            act = self.policy.select_action(batch)
        return self._unprocess(act).reshape(-1).astype(np.float64)

    def predict_chunk(self, obs: dict[str, Any]) -> np.ndarray:
        """Return ``(H, 14)`` predicted action chunk for the current observation."""
        import torch

        batch = self._prepare(obs)
        with torch.no_grad():
            if hasattr(self.policy, "predict_action_chunk"):
                chunk = self.policy.predict_action_chunk(batch)
            else:
                chunk = self.policy.select_action(batch)
        arr = self._unprocess(chunk)
        if arr.ndim == 3:
            arr = arr[0]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr.astype(np.float64)


def _pad_chunk_horizon(chunk: np.ndarray, horizon: int) -> np.ndarray:
    c = chunk[:horizon]
    if len(c) < horizon:
        c = np.concatenate([c, np.repeat(c[-1:], horizon - len(c), axis=0)], axis=0)
    return c.astype(np.float64)


def run_aloha_episode(
    env: Any,
    policy: Any,
    mode: str,
    cfg: AlohaEvalConfig,
    seed: int,
    collect_right_chunks: bool = False,
) -> dict[str, Any]:
    """Run one closed-loop Aloha episode under ``act_stock``, ``act_bridge``, or ``act_bridge_gate``."""
    if mode not in ("act_stock", "act_bridge", "act_bridge_gate"):
        raise ValueError(f"unsupported mode: {mode}")

    obs, info = env.reset(seed=seed)
    policy.reset()

    dt = 1.0 / cfg.policy_hz
    q0 = np.asarray(obs["agent_pos"], dtype=np.float64).reshape(-1)
    dim = len(q0)

    bridge = PolicyBridge(
        BridgeConfig(dim=dim, policy_hz=cfg.policy_hz, control_hz=cfg.policy_hz, max_step=cfg.max_step)
    )
    bridge.reset(q0)
    gate = AuthorityGate(
        dim,
        GateConfig(enabled=(mode == "act_bridge_gate"), sigma_e=0.85, sigma_tau=40.0),
    )
    gate.reset(q0)

    e_norms: list[float] = []
    alphas: list[float] = []
    cmds: list[np.ndarray] = []
    infer_ms: list[float] = []
    right_chunks: list[np.ndarray] = []

    max_reward = 0.0
    success = bool(info.get("is_success", False))

    for step in range(cfg.max_steps):
        ti = step * dt
        q = np.asarray(obs["agent_pos"], dtype=np.float64).reshape(-1)

        if mode == "act_stock":
            t0 = time.perf_counter()
            q_des = np.asarray(policy.select_action(obs), dtype=np.float64).reshape(-1)
            infer_ms.append((time.perf_counter() - t0) * 1000.0)
            alpha = 1.0
            e = q_des - q
        else:
            if step % cfg.stride == 0:
                t0 = time.perf_counter()
                chunk = np.asarray(policy.predict_chunk(obs), dtype=np.float64)
                infer_ms.append((time.perf_counter() - t0) * 1000.0)
                bridge.push_chunk(chunk, ti)
                if collect_right_chunks and chunk.shape[1] >= 14:
                    right_chunks.append(_pad_chunk_horizon(chunk[:, 7:14], cfg.horizon))
            q_pol, qd_pol, qdd_pol = bridge.reference(ti)
            e = q_pol - q
            tau_fb_proxy = cfg.kp_proxy * e
            q_des, _, _, alpha = gate.update(e, tau_fb_proxy, q_pol, qd_pol, qdd_pol, dt)

        obs, reward, terminated, truncated, info = env.step(q_des.astype(np.float32))
        r = float(reward)
        max_reward = max(max_reward, r)
        if bool(info.get("is_success", False)) or r >= 4.0:
            success = True

        e_norms.append(float(np.linalg.norm(e)))
        alphas.append(float(alpha))
        cmds.append(q_des.copy())

        if terminated or truncated:
            break

    cmd_arr = np.stack(cmds, axis=0)
    if len(cmd_arr) > 3:
        jerk = np.diff(cmd_arr, n=3, axis=0) / (dt**3)
        cmd_jerk_rms = float(np.sqrt(np.mean(jerk**2)))
    else:
        cmd_jerk_rms = 0.0

    return {
        "mode": mode,
        "seed": seed,
        "steps": len(cmds),
        "success": success,
        "max_reward": max_reward,
        "track_rmse": float(np.sqrt(np.mean(np.square(e_norms)))),
        "cmd_jerk_rms": cmd_jerk_rms,
        "alpha_mean": float(np.mean(alphas)),
        "alpha_min": float(np.min(alphas)),
        "infer_ms_mean": float(np.mean(infer_ms)) if infer_ms else 0.0,
        "right_chunks": right_chunks,
    }


def _skip_unused_aloha_cameras(env: Any) -> bool:
    """Skip rendering unused 'angle'/'front_close' views when gym_aloha only reads 'top'."""
    try:
        dm_env = env.unwrapped._env
        task = dm_env._task
        obs_type = getattr(env.unwrapped, "obs_type", None)
        if obs_type not in ("pixels", "pixels_agent_pos"):
            return False
        orig_cls = type(task)

        def _fast_get_observation(physics: Any):
            obs = {
                "qpos": task.get_qpos(physics),
                "qvel": task.get_qvel(physics),
                "env_state": task.get_env_state(physics),
                "images": {"top": physics.render(height=480, width=640, camera_id="top")},
            }
            return obs

        if hasattr(orig_cls, "get_observation"):
            task.get_observation = _fast_get_observation
            return True
    except Exception:
        pass
    return False


def run_aloha_ablation(
    cfg: AlohaEvalConfig,
    out_dir: Path | str,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], Path]:
    """Evaluate frozen ACT across stock, bridged, and gated modes in ``gym_aloha``."""
    import gymnasium as gym
    import gym_aloha  # noqa: F401

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    adapter = FrozenACTAdapter.from_pretrained(cfg.policy_id, cfg.dataset_id, device=device)
    env = gym.make(cfg.env_id, obs_type="pixels_agent_pos", render_mode="rgb_array")
    if _skip_unused_aloha_cameras(env):
        print("Aloha fast obs: rendering 'top' camera only", flush=True)

    modes = ("act_stock", "act_bridge", "act_bridge_gate")
    summary_rows: list[dict[str, Any]] = []
    chunks_path = out_path / "act_live_chunks.npz"

    try:
        for mode in modes:
            ep_results = []
            for ep in range(cfg.n_episodes):
                ep_seed = cfg.seed + ep
                t_ep = time.perf_counter()
                res = run_aloha_episode(
                    env,
                    adapter,
                    mode=mode,
                    cfg=cfg,
                    seed=ep_seed,
                    collect_right_chunks=(mode == "act_bridge" and ep == 0),
                )
                if mode == "act_bridge" and ep == 0 and res["right_chunks"]:
                    save_chunks(
                        chunks_path,
                        res["right_chunks"],
                        meta={
                            "policy_id": cfg.policy_id,
                            "env_id": cfg.env_id,
                            "episode": 0,
                            "arm": "right",
                            "n_chunks": len(res["right_chunks"]),
                            "horizon": cfg.horizon,
                            "stride": cfg.stride,
                        },
                    )
                    print(f"wrote {chunks_path} ({len(res['right_chunks'])} chunks)", flush=True)
                ep_results.append(res)
                print(
                    f"[{mode}] ep {ep + 1}/{cfg.n_episodes}  "
                    f"succ={res['success']}  rew={res['max_reward']:.1f}  "
                    f"steps={res['steps']}  ({time.perf_counter() - t_ep:.1f}s)",
                    flush=True,
                )

            row = {
                "mode": mode,
                "n_episodes": cfg.n_episodes,
                "success_rate": float(np.mean([r["success"] for r in ep_results])),
                "mean_max_reward": float(np.mean([r["max_reward"] for r in ep_results])),
                "mean_steps": float(np.mean([r["steps"] for r in ep_results])),
                "track_rmse": float(np.mean([r["track_rmse"] for r in ep_results])),
                "cmd_jerk_rms": float(np.mean([r["cmd_jerk_rms"] for r in ep_results])),
                "alpha_mean": float(np.mean([r["alpha_mean"] for r in ep_results])),
                "alpha_min": float(np.min([r["alpha_min"] for r in ep_results])),
                "infer_ms_mean": float(np.mean([r["infer_ms_mean"] for r in ep_results])),
            }
            summary_rows.append(row)
    finally:
        env.close()

    (out_path / "act_aloha_ablation.json").write_text(
        json.dumps({"config": asdict(cfg), "results": summary_rows}, indent=2)
    )

    return summary_rows, chunks_path
