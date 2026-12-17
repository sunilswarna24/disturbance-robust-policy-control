# ACT Realtime Controls

Bridge a **low-rate learned action-chunk stream** into a **high-rate model-based torque loop** (inverse dynamics / gravity compensation + PD), with a residual **authority gate**.

Sim only. Two clear layers:
- **`arm7` torque path (CPU):** 1 kHz inverse dynamics / gravity comp + PD + torque limits on a 7-DoF MuJoCo arm, driven by synthetic chunks, open Aloha demo chunks, or dumped live ACT chunks.
- **Aloha live path (Colab GPU):** frozen Hugging Face ACT (`lerobot/act_aloha_sim_transfer_cube_human`) wired via `obs → predict_action_chunk → PolicyBridge → AuthorityGate → env.step(q_des)` on `gym_aloha/AlohaTransferCube-v0`. This supervises the **joint-command layer**; `gym_aloha` keeps its own internal position actuators (it does not run the 1 kHz `arm7` torque controller).

| Phase | Status | Notes |
|-------|--------|-------|
| 1 Bridge + ID/gcomp + limits | Done | `PolicyBridge`, `ModelBasedController`, `TorqueLimiter` |
| 2 Authority gate | Done | residual / effort → α |
| 3 Offline ablation (CPU) | Done | PD vs ID vs ID+gate + EE disturbance |
| 4 Open Aloha demo → ID stack | Done | `fetch_demo_chunks.py` + `replay_demo_chunks.py` (CPU) |
| 5 Frozen ACT on Colab + live replay | Done | `colab_act_bridge.ipynb` (`N=5` Aloha eval + real ACT chunk replay on `arm7`) |

Limits: synthetic chunks are not a trained policy; `gym_aloha` is position-controlled (`50 Hz`) and renders on CPU Mesa on Colab (`~40 s/ep` with `top`-only obs); `arm7` runs torque control at `1 kHz`.

## Layout

```
src/act_controls/   bridge, controller, gate, limits, plant, chunks, act_chunks, aloha_live, rollout
assets/arm7.xml     7-DoF torque-controlled arm
scripts/            offline_ablation.py, fetch_demo_chunks.py, replay_demo_chunks.py, eval_aloha_live.py
notebooks/          colab_act_bridge.ipynb (Colab T4 GPU run)
tests/              test_bridge_wiring.py
results/            plots / JSON / npz from runs (gitignored)
```

## Setup

```powershell
cd act-realtime-controls
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run (CPU)

```powershell
python -m unittest tests.test_bridge_wiring -v
python scripts/offline_ablation.py

# Open Aloha transfer-cube demo actions → arm7 ID stack (no GPU):
python scripts/fetch_demo_chunks.py
python scripts/replay_demo_chunks.py

# Replay dumped live ACT chunks → arm7 ID stack:
python scripts/replay_demo_chunks.py --chunks results/act_live_chunks.npz --out-prefix act_live_ablation --title "Live ACT chunks -> arm7 ID stack"
```

## Stack

`arm7` 1 kHz torque loop:

```
chunk @ 20 Hz  →  PolicyBridge  →  AuthorityGate(α)  →  ID/gcomp + PD  →  τ limits  →  MuJoCo (arm7)
                     ↑________________ residual e, τ_fb _________________|
```

Aloha `50 Hz` command bridge:

```
obs (top RGB + qpos)  →  FrozenACTAdapter  →  PolicyBridge  →  AuthorityGate(α)  →  env.step(q_des)
                                                ↑________ residual e, Kp·e _________|
```

| Mode (`arm7`) | Law |
|------|-----|
| `pd` | τ = Kp e + Kd ė |
| `gcomp_pd` | τ = g(q) + Kp e + Kd ė |
| `id_pd` | τ = ID(q, q̇, q̈*) + Kp e + Kd ė |

Gate: α decays when ‖e‖ or ‖τ_fb‖ spikes; reference blends toward a safe hold.

## Colab (frozen ACT)

Open `notebooks/colab_act_bridge.ipynb`, **Runtime → Change runtime type → T4 GPU**, and upload/extract `act-realtime-controls` into `/content/act-realtime-controls`. The notebook:

1. Installs `lerobot` plus `dm_control` / `gym-aloha` (`--no-deps` on Python 3.13+ to skip `labmaze`)
2. Loads `lerobot/act_aloha_sim_transfer_cube_human` via `FrozenACTAdapter`
3. Runs `scripts/eval_aloha_live.py --n-episodes 5 --stride 16 --horizon 16 --device cuda` → `results/act_aloha_ablation.json` & `results/act_live_chunks.npz`
4. Replays episode-0 right-arm chunks on `arm7` → `results/act_live_ablation.*`

## Real runs

Locked `arm7` parameters: `dt = 0.001 s` (1 kHz), policy stream `20 Hz`, chunk horizon `16`, EE disturbance `(28, 0, -12)` N for `0.25 s`, `Kp = 80`, `Kd = 8`.

### 1. Synthetic chunks → `arm7` (`results/offline_ablation.json`)

| Mode | track RMSE (rad) | τ RMS (N·m) | e peak in disturb | α mean | α disturb min |
|--|--:|--:|--:|--:|--:|
| `pd` | 0.0531 | 4.064 | 0.186 | 1.000 | 1.000 |
| `id` | 0.0446 | 3.206 | 0.226 | 1.000 | 1.000 |
| `id_gate` | 0.0437 | 3.113 | 0.227 | 0.977 | 0.874 |

### 2. Open Aloha demo chunks → `arm7` (`results/demo_chunk_ablation.json`, 50 chunks × 16)

| Mode | track RMSE (rad) | τ RMS (N·m) | α mean |
|--|--:|--:|--:|
| `pd` | 0.0632 | 3.876 | 1.000 |
| `id_pd` | 0.0493 | 3.787 | 1.000 |
| `id_pd_gate` | 0.0495 | 3.784 | 0.998 |

### 3. Live frozen ACT on Aloha (`results/act_aloha_ablation.json`, Colab T4, `N=5`, `stride=16`, `max_steps=400`)

| Mode | success (`N=5`) | mean max reward | track RMSE | cmd jerk RMS | α mean (min) | infer ms |
|--|--:|--:|--:|--:|--:|--:|
| `act_stock` | 0.80 (4/5) | 3.60 | 0.3507 | 1676.4 | 1.000 (1.000) | 4.4 |
| `act_bridge` | 0.20 (1/5) | 2.00 | 0.3249 | 3780.6 | 1.000 (1.000) | 25.9 |
| `act_bridge_gate` | 0.00 (0/5) | 2.00 | 0.3306 | 2419.2 | 0.914 (0.582) | 25.9 |

Notes on `N=5` Aloha eval: `act_stock` queries `select_action` step-by-step (`4.4 ms` amortized) with ACT's built-in chunking/ensembling; pushing open-loop 16-step chunks every `stride=16` steps via `PolicyBridge` raises boundary command jerk (`3780.6` vs `1676.4`) and drops transfer success (`0.20`). Enabling `AuthorityGate` trims command jerk (`2419.2`) with `α_min = 0.582`, but blending toward a safe hold slows/stalls reaching before cube handoff (`0/5` transfers, `2.00` mean reward = right-arm lift).

### 4. Live frozen ACT chunks → `arm7` (`results/act_live_ablation.json`, 19 chunks × 16 from ep 0)

| Mode | track RMSE (rad) | τ RMS (N·m) | α mean |
|--|--:|--:|--:|
| `pd` | 0.0625 | 5.381 | 1.000 |
| `id_pd` | 0.0374 | 5.296 | 1.000 |
| `id_pd_gate` | 0.0373 | 5.297 | 0.998 |
