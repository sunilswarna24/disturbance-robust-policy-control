"""Smoke tests for live Aloha obs→chunks→PolicyBridge wiring and chunk replay."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from act_controls.act_chunks import load_chunks, save_chunks
from act_controls.aloha_live import AlohaEvalConfig, FrozenACTAdapter, obs_to_lerobot_batch, run_aloha_episode

try:
    import torch
except ImportError:
    torch = None


class _MockEnv:
    def __init__(self, dim: int = 14, horizon_steps: int = 32):
        self.dim = dim
        self.horizon_steps = horizon_steps
        self.step_i = 0
        self.q = np.zeros(dim)

    def reset(self, seed: int = 0):
        self.step_i = 0
        self.q = np.zeros(self.dim)
        return self._obs(), {"is_success": False}

    def _obs(self):
        return {
            "pixels": {"top": np.zeros((16, 16, 3), dtype=np.uint8)},
            "agent_pos": self.q.copy(),
        }

    def step(self, action: np.ndarray):
        self.step_i += 1
        self.q = 0.5 * self.q + 0.5 * np.asarray(action, dtype=np.float64)
        done = self.step_i >= self.horizon_steps
        reward = 4.0 if done else 1.0
        return self._obs(), reward, done, False, {"is_success": done}


class _MockPolicy:
    def reset(self) -> None:
        self._k = 0

    def select_action(self, obs: dict) -> np.ndarray:
        self._k += 1
        return np.full(14, 0.05 * self._k, dtype=np.float64)

    def predict_chunk(self, obs: dict) -> np.ndarray:
        q = np.asarray(obs["agent_pos"], dtype=np.float64)
        steps = np.arange(1, 33, dtype=np.float64)[:, None]
        return q[None, :] + 0.01 * steps


class TestBridgeWiring(unittest.TestCase):
    def test_aloha_episode_modes_and_chunk_dump(self) -> None:
        env = _MockEnv()
        policy = _MockPolicy()
        cfg = AlohaEvalConfig(n_episodes=1, max_steps=32, stride=16, horizon=16)

        for mode in ("act_stock", "act_bridge", "act_bridge_gate"):
            res = run_aloha_episode(
                env,
                policy,
                mode=mode,
                cfg=cfg,
                seed=0,
                collect_right_chunks=(mode == "act_bridge"),
            )
            self.assertTrue(res["success"])
            self.assertEqual(res["steps"], 32)
            self.assertGreaterEqual(res["alpha_min"], 0.15)
            if mode == "act_bridge":
                self.assertEqual(len(res["right_chunks"]), 2)
                self.assertEqual(res["right_chunks"][0].shape, (16, 7))

    def test_save_load_chunks_roundtrip(self) -> None:
        chunks = [np.zeros((16, 7)) for _ in range(3)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "chunks.npz"
            save_chunks(p, chunks, meta={"episode": 0})
            arr, meta = load_chunks(p)
            self.assertEqual(arr.shape, (3, 16, 7))
            self.assertEqual(meta["episode"], 0)
            self.assertTrue(json.loads(p.with_suffix(".json").read_text())["episode"] == 0)

    @unittest.skipIf(torch is None, "torch not installed in this env")
    def test_obs_to_lerobot_batch_and_adapter(self) -> None:
        obs = {
            "pixels": {"top": np.zeros((480, 640, 3), dtype=np.uint8)},
            "agent_pos": np.zeros(14, dtype=np.float32),
        }
        batch = obs_to_lerobot_batch(obs, device="cpu")
        self.assertEqual(tuple(batch["observation.state"].shape), (1, 14))
        self.assertEqual(tuple(batch["observation.images.top"].shape), (1, 3, 480, 640))

        class _TorchPolicy:
            def reset(self) -> None:
                pass

            def select_action(self, x: dict) -> torch.Tensor:
                return torch.zeros((1, 14), dtype=torch.float32)

            def predict_action_chunk(self, x: dict) -> torch.Tensor:
                return torch.ones((1, 100, 14), dtype=torch.float32)

        adapter = FrozenACTAdapter(_TorchPolicy(), device="cpu")
        self.assertEqual(adapter.select_action(obs).shape, (14,))
        chunk = adapter.predict_chunk(obs)
        self.assertEqual(chunk.shape, (100, 14))
        self.assertTrue(np.allclose(chunk, 1.0))


if __name__ == "__main__":
    unittest.main()
