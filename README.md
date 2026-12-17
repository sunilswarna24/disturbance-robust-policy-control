# Policy-to-Torque DOB (`policy-to-torque-dob`)

Bridge **low-rate learned manipulation policies (20 Hz)** into **high-rate model-based torque loops (500 Hz – 1 kHz)** with a Generalized Momentum Disturbance Observer, without retraining the policy.

Sim only. Three layers:
- **Franka Lift torque + Momentum DOB (robosuite, main track):** frozen 20 Hz BC-RNN emitting EE deltas (`OSC_POSE` action language) executed on `JOINT_TORQUE` via a 500 Hz operational-space impedance controller ($\Lambda$ + dynamically consistent nullspace + `TorqueLimiter`) and a 500 Hz Generalized Momentum Disturbance Observer (`MomentumDOB`).
- **`arm7` torque path (CPU):** 1 kHz inverse dynamics / gravity comp + PD + torque limits + residual `AuthorityGate` on a 7-DoF MuJoCo arm.
- **Aloha live path (Colab GPU):** frozen Hugging Face ACT (`lerobot/act_aloha_sim_transfer_cube_human`) wired via `PolicyBridge → AuthorityGate → env.step(q_des)` on `gym_aloha/AlohaTransferCube-v0` (position-controlled `50 Hz` command layer).

| Phase | Status | Notes |
|-------|--------|-------|
| 1 Bridge + ID/gcomp + limits | Done | `PolicyBridge`, `ModelBasedController`, `TorqueLimiter` |
| 2 Authority gate | Done | residual / effort → α |
| 3 Offline ablation (CPU) | Done | PD vs ID vs ID+gate + EE disturbance |
| 4 Open Aloha demo → ID stack | Done | `fetch_demo_chunks.py` + `replay_demo_chunks.py` |
| 5 Frozen ACT on Colab + live replay | Done | `colab_act_bridge.ipynb` (`N=5` Aloha eval + real ACT chunk replay) |
| 6 Franka Lift operational-space parity (Phase A) | Done | `TaskImpedanceController` on `JOINT_TORQUE`: **5/5 vs 5/5** stock OSC |
| 7 Franka Lift 500 Hz Momentum DOB (Phase B) | Done | **100% (20/20)** across 4 stress cases vs **40% (8/20)** stock OSC, zero retraining |

Limits: simulation only (fixed-base manipulation, no hardware latency or encoder noise); Franka BC-RNN evals use `N=5` identical seeds per case on Colab (`mujoco==2.3.7`, `robosuite@v1.4.1`, `robomimic@v0.4.0`); `gym_aloha` is position-controlled (`50 Hz`).

## Layout

```
src/act_controls/
  task_impedance.py   500 Hz operational-space impedance (Lambda, nullspace, SO(3), anti-double-gcomp)
  dob.py              500 Hz Generalized Momentum DOB (actuator-clipped anti-windup, wrist-safe caps)
  disturbance.py      phase-based EE wrench & plant-uncertainty suite (payload, friction, drag, bump)
  franka_lift.py      dual robosuite 1.4/1.5 Panda Lift factory & live MuJoCo state helpers
  limits.py           torque saturation and rate limiter
  bridge.py, controller.py, gate.py, plant.py, rollout.py, chunks.py, act_chunks.py, aloha_live.py
assets/
  arm7.xml            7-DoF torque-controlled arm
  media/              plots and side-by-side GIFs from real runs
scripts/
  eval_bc_rnn_parity.py     Phase A: frozen BC-RNN osc_stock vs ours
  eval_bc_rnn_phase_b.py    Phase B: osc_stock vs ours_baseline vs ours_dob + plots + GIFs
  bench_dob_local.py        local CPU/MuJoCo DOB physics benchmark (no policy)
  offline_ablation.py, fetch_demo_chunks.py, replay_demo_chunks.py, eval_aloha_live.py
notebooks/
  colab_bc_rnn_parity.ipynb, colab_bc_rnn_phase_b.ipynb, colab_act_bridge.ipynb
tests/
  test_dob_unit.py, test_task_impedance_unit.py, test_disturbance_unit.py,
  test_torque_plant_unit.py, test_bridge_wiring.py
results/              run outputs (gitignored)
```

## Setup

```powershell
git clone https://github.com/sunilswarna24/policy-to-torque-dob.git
cd policy-to-torque-dob
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional for local robosuite 1.5 physics checks:
pip install -r requirements-franka.txt
```

## Run (local)

```powershell
python -m unittest discover -s tests -v
python scripts/bench_dob_local.py
python scripts/offline_ablation.py
```

Colab notebooks (zoo pin stack: Python 3.11, `mujoco==2.3.7`, `torch==2.4.1`, `robosuite@v1.4.1`, `robomimic@v0.4.0`):
- Phase A parity: `notebooks/colab_bc_rnn_parity.ipynb`
- Phase B disturbances & uncertainty: `notebooks/colab_bc_rnn_phase_b.ipynb`
- Frozen ACT on Aloha: `notebooks/colab_act_bridge.ipynb`

---

## Franka Lift Control Law (20 Hz policy → 500 Hz torque)

```
obs @ 20 Hz → Frozen BC-RNN → Δpose (achieved-delta) → 500 Hz Opspace Impedance + Momentum DOB → TorqueLimiter → JOINT_TORQUE
                                                                ↑________ live M(q), J(q), q̇, τ_applied ________|
```

Each 20 Hz policy step executes across the 25 MuJoCo physics substeps (`dt = 0.002 s`), preserving stock gripper speed and episode horizon while recomputing torques at 500 Hz:

- **Operational-space impedance:** $\tau_{\text{task}} = J^T \Lambda (K_p e - K_d \dot{x}) + N^T M (k_{n,p}(q_0 - q) - k_{n,d}\dot{q}) + \tau_g$, with decoupled $\Lambda_p = (J_p M^{-1} J_p^T)^+$, $\Lambda_r = (J_r M^{-1} J_r^T)^+$, dynamically consistent nullspace $N = I - M^{-1} J^T \Lambda J$, and SO(3) log-map orientation error.
- **500 Hz Generalized Momentum DOB (`dob.py`):** estimates external and unmodeled torques without differentiating $\dot{q}$:
  $$z_k = z_{k-1} + (\tau_{\text{applied}, k-1} - \tau_{\text{bias}, k-1} + r_{k-1})\Delta t + (M_k - M_{k-1})\dot{q}_{k-1}, \qquad r_k = K_O (M_k \dot{q}_k - p_0 - z_k)$$
  and injects bounded feedforward cancellation $-\beta\,\text{clip}(r_k, \pm \tau_{\text{dob,max}})$ ($K_O = 40\text{ rad/s}$, $\beta = 0.90$, capped at $65\%$ of each joint's physical actuator limit; actual actuator-clipped torque fed back for anti-windup).

---

## Franka Lift Results (Frozen BC-RNN, Colab pins)

### Phase A — Clean Lift Parity (`results/bc_rnn_parity.json`, `N=5`, horizon 400)

| Mode | Success | Mean steps | Mean EE error | Max EE error | Saturation (`sat_frac`) |
|------|--------:|-----------:|--------------:|-------------:|------------------------:|
| `osc_stock` (`OSC_POSE`) | **1.00 (5/5)** | 43.6 | — | — | — |
| `ours` (`TaskImpedanceController`, DOB off) | **1.00 (5/5)** | 41.4 | 23.2 mm | 53.1 mm | 0.58% |

### Phase B — Disturbances & Model Uncertainty (`results/bc_rnn_phase_b.json`, `N=5`, identical per-episode seeds)

| Case | `osc_stock` | `ours_baseline` (DOB off) | **`ours_dob` (500 Hz DOB)** | `ours_dob` mean steps | `ours_dob` sat |
|------|------------:|--------------------------:|----------------------------:|----------------------:|---------------:|
| `clean` | 100% (5/5) | 100% (5/5) | **100% (5/5)** | 44.4 | 0.46% |
| `sustained_drag_45N` (45 N lateral drag) | 20% (1/5) | 40% (2/5) | **100% (5/5)** | 63.2 | 3.25% |
| `bump_approach_50N` (50 N reach knock) | 100% (5/5) | 100% (5/5) | **100% (5/5)** | 52.4 | 1.96% |
| `unmodeled_payload_3p5kg` (3.5 kg wrist error) | 0% (0/5) | 0% (0/5) | **100% (5/5)** | 43.2 | 2.09% |
| `joint_friction_10Nm` (+10/+3 N·m stiction) | 40% (2/5) | 40% (2/5) | **100% (5/5)** | 47.0 | 0.67% |
| **All 4 stress cases (20 eps)** | **40% (8/20)** | **45% (9/20)** | **100% (20/20)** | — | **≤ 3.3%** |

![Phase B frozen BC-RNN benchmark](assets/media/bc_rnn_phase_b_summary.png)

Side-by-side rollouts on identical seeds (left: Stock OSC, right: Ours + 500 Hz DOB):

| Unmodeled 3.5 kg wrist payload (`0% → 100%`) | 45 N sustained lateral drag (`20% → 100%`) | Unmodeled joint stiction (`40% → 100%`) |
|---|---|---|
| ![Unmodeled payload](assets/media/gif_unmodeled_payload_3p5kg_osc_vs_dob.gif) | ![Sustained drag](assets/media/gif_sustained_drag_45N_osc_vs_dob.gif) | ![Joint friction](assets/media/gif_joint_friction_10Nm_osc_vs_dob.gif) |

### Local MuJoCo DOB Tracking Verification (`results/local_dob_benchmark.json`, robosuite 1.5, closed-loop EE reference)

![Local DOB benchmark](assets/media/local_dob_benchmark.png)

---

## Earlier `arm7` & Aloha Runs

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

### 4. Live frozen ACT chunks → `arm7` (`results/act_live_ablation.json`, 19 chunks × 16 from ep 0)

| Mode | track RMSE (rad) | τ RMS (N·m) | α mean |
|--|--:|--:|--:|
| `pd` | 0.0625 | 5.381 | 1.000 |
| `id_pd` | 0.0374 | 5.296 | 1.000 |
| `id_pd_gate` | 0.0373 | 5.297 | 0.998 |
