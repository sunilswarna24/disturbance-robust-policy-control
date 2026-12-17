# Disturbance-Robust Policy Control

**Zero retraining, zero domain randomization:** a 500 Hz operational-space torque controller with a Generalized Momentum Disturbance Observer (DOB) runs underneath a frozen 20 Hz manipulation policy, rejecting unmodeled payloads, external wrenches, and joint friction without touching policy weights.

- **Task:** 7-DoF Franka Panda cube-grasping and lifting (`Lift`, MuJoCo / robosuite `JOINT_TORQUE`) under unmodeled disturbances and dynamics mismatch — 45 N lateral drag, 50 N reach knocks, a 3.5 kg wrist payload error, and +10 N·m joint stiction.
- **Policy:** a pretrained, frozen 20 Hz robomimic **BC-RNN** imitation policy trained on clean human demonstrations (`OSC_POSE` end-effector pose deltas + gripper commands).
- **Result:** matches stock robosuite `OSC_POSE` on clean Lift (**5/5 vs 5/5**) and raises success across all four stress cases from **40% (8/20)** to **100% (20/20)** on identical episode seeds.

![Unmodeled 3.5 kg wrist payload: Stock OSC vs Impedance + 500 Hz DOB](assets/media/gif_unmodeled_payload_3p5kg_osc_vs_dob.gif)

*Same frozen 20 Hz BC-RNN checkpoint (zero fine-tuning), identical episode seed, unmodeled 3.5 kg wrist payload. Stock `OSC_POSE` (left) sags and times out at 400 steps (0/5); 500 Hz Impedance + DOB (right) cancels the payload torque and lifts cleanly in 45 steps (5/5).*

## Results

### Phase B — Disturbances & Model Uncertainty (`N=5`, identical per-episode cube seeds)

Same frozen policy weights across every row — no retraining, no domain randomization, and all four stress modes are unmodeled in `qfrc_bias`. Toggling only the DOB on the same 500 Hz torque controller (`Impedance (no DOB)` vs `Impedance + 500 Hz DOB`) isolates the disturbance observer's contribution:

| Stress case | Stock OSC (`OSC_POSE`) | Impedance (no DOB) | **Impedance + 500 Hz DOB** | Mean steps (DOB) | Torque sat (DOB) |
|-------------|-----------------------:|-------------------:|---------------------------:|-----------------:|-----------------:|
| `clean` | 100% (5/5) | 100% (5/5) | **100% (5/5)** | 44.4 | 0.46% |
| `sustained_drag_45N` (45 N lateral drag) | 20% (1/5) | 40% (2/5) | **100% (5/5)** | 63.2 | 3.25% |
| `bump_approach_50N` (50 N reach knock) | 100% (5/5) | 100% (5/5) | **100% (5/5)** | 52.4 | 1.96% |
| `unmodeled_payload_3p5kg` (3.5 kg wrist error) | 0% (0/5) | 0% (0/5) | **100% (5/5)** | 43.2 | 2.09% |
| `joint_friction_10Nm` (+10/+3 N·m stiction) | 40% (2/5) | 40% (2/5) | **100% (5/5)** | 47.0 | 0.67% |
| **All 4 stress cases (20 eps)** | **40% (8/20)** | **45% (9/20)** | **100% (20/20)** | — | **≤ 3.3%** |

Transient knocks (`bump_approach_50N`) recover under impedance alone, though DOB cuts torque saturation from 11.7% to 1.96%. Persistent unmodeled loads (drag, payload, stiction) create steady-state pose offsets that break grasps under pure impedance; the 500 Hz DOB estimates and cancels them inside ~25 ms without touching policy weights.

![Phase B frozen BC-RNN benchmark](assets/media/bc_rnn_phase_b_summary.png)

### Phase A — Clean Lift Parity (`N=5`, horizon 400)

Before adding disturbances, the 500 Hz torque loop was verified against stock `OSC_POSE` on clean Lift to rule out baseline regressions:

| Controller | Success | Mean steps | Mean EE error | Max EE error | Torque sat |
|------------|--------:|-----------:|--------------:|-------------:|-----------:|
| Stock OSC (`OSC_POSE`) | **100% (5/5)** | 43.6 | — | — | — |
| Impedance (no DOB) | **100% (5/5)** | 41.4 | 23.2 mm | 53.1 mm | 0.58% |

### Additional Stress Rollouts & Local DOB Verification

**45 N sustained lateral drag (20% → 100%, 3.5× faster on shared seed)**

![45 N sustained lateral drag: Stock OSC vs Impedance + 500 Hz DOB](assets/media/gif_sustained_drag_45N_osc_vs_dob.gif)

**Unmodeled joint stiction & damping (40% → 100%, 1.9× faster on shared seed)**

![Unmodeled joint stiction: Stock OSC vs Impedance + 500 Hz DOB](assets/media/gif_joint_friction_10Nm_osc_vs_dob.gif)

**Local MuJoCo physics verification (robosuite 1.5, closed-loop EE reference without policy):** confirms that the DOB residual norm $\|\hat{r}\|$ tracks true external joint torque $\|J^T F_{\text{ext}}\|$ across the 45 N drag window and cuts steady-state EE tracking error back toward clean baseline.

![Local DOB benchmark](assets/media/local_dob_benchmark.png)

## How It Works

```text
obs @ 20 Hz ─▶ Frozen BC-RNN ─▶ delta pose (achieved-delta)
                                       │
                                       ▼
          500 Hz Opspace Impedance + Momentum DOB ─▶ TorqueLimiter ─▶ JOINT_TORQUE
                       ▲                                                   │
                       └─────── live M(q), J(q), qdot, tau_applied ────────┘
```

Each 20 Hz policy action executes across all 25 MuJoCo physics substeps (`dt = 0.002 s`), preserving stock gripper cadence and episode horizon while recomputing joint torques at 500 Hz:

1. **Achieved-delta action semantics:** policy deltas scale to `±0.05 m` / `±0.5 rad` relative to the live end-effector pose (`p_des = p_curr + dp`, `R_des = exp([dtheta]x) R_curr`), matching `OSC_POSE` and preventing target integrator windup.
2. **Operational-space impedance (`task_impedance.py`):** decoupled operational-space inertia ($\Lambda_p$, $\Lambda_r$), dynamically consistent nullspace $N = I - M^{-1} J^T \Lambda J$ ($J M^{-1} N^T = 0$), SO(3) log-map orientation error, and automatic cancellation of robosuite 1.4.1's built-in torque compensation to avoid double gravity bias.
3. **Generalized Momentum DOB (`dob.py`):** estimates external wrenches, unmodeled payload weight, and joint stiction/damping without differentiating $\dot{q}$, then injects bounded feedforward cancellation $-\beta \cdot \text{clip}(r_k, \pm \tau_{\text{dob,max}})$ ($K_O = 40\text{ rad/s}$, $\beta = 0.90$, capped at 65% of each joint's physical actuator limit; actuator-clipped $\tau_{\text{applied}}$ feeds back into $z_k$ for anti-windup).

$$
\tau_{\text{task}} = J^T \Lambda (K_p e - K_d \dot{x}) + N^T M \left(k_{n,p}(q_0 - q) - k_{n,d}\dot{q}\right) + \tau_g
$$

$$
z_k = z_{k-1} + (\tau_{\text{applied}, k-1} - \tau_{\text{bias}, k-1} + r_{k-1})\Delta t + (M_k - M_{k-1})\dot{q}_{k-1}, \qquad r_k = K_O (M_k \dot{q}_k - p_0 - z_k)
$$

## Project Layout

```text
src/policy_to_torque/
  task_impedance.py   500 Hz operational-space impedance (Lambda, nullspace, SO(3), anti-double-gcomp)
  dob.py              500 Hz Generalized Momentum DOB (actuator-clipped anti-windup, wrist-safe caps)
  disturbance.py      phase-based EE wrench & plant-uncertainty suite (payload, friction, drag, bump)
  franka_lift.py      dual robosuite 1.4/1.5 Panda Lift factory & live MuJoCo state helpers
  limits.py           torque saturation and rate limiter
  torque_plant.py     gravity/bias torques and JOINT_TORQUE action packing
scripts/
  eval_bc_rnn_parity.py     Phase A: frozen BC-RNN clean Lift parity
  eval_bc_rnn_phase_b.py    Phase B: 3-arm disturbance & uncertainty benchmark + plots + GIFs
  bench_dob_local.py        local MuJoCo DOB physics benchmark (no policy)
  smoke_lift_torque.py      gravity-hold vs zero-torque sanity check
  fetch_bc_rnn_lift.py      robomimic zoo checkpoint downloader
notebooks/
  colab_bc_rnn_parity.ipynb, colab_bc_rnn_phase_b.ipynb
tests/
  test_dob_unit.py, test_task_impedance_unit.py, test_disturbance_unit.py, test_torque_plant_unit.py
assets/media/               summary plots and side-by-side rollout GIFs
results/                    run outputs (gitignored)
```

## Setup & Run

```powershell
git clone https://github.com/sunilswarna24/disturbance-robust-policy-control.git
cd disturbance-robust-policy-control
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Unit tests (no robosuite required):
python -m unittest discover -s tests -v

# Local MuJoCo DOB physics benchmark (requires robosuite):
pip install -r requirements-franka.txt
python scripts/bench_dob_local.py
```

Frozen BC-RNN evaluations run on Colab under robomimic zoo pins (Python 3.11, `mujoco==2.3.7`, `torch==2.4.1`, `robosuite@v1.4.1`, `robomimic@v0.4.0`):
- Phase A parity: `notebooks/colab_bc_rnn_parity.ipynb`
- Phase B disturbances & uncertainty: `notebooks/colab_bc_rnn_phase_b.ipynb`

## Status & Limits

| Phase | Status | Result |
|-------|--------|--------|
| A — Clean Lift parity | Done | Impedance (no DOB): **5/5** (41.4 steps) vs Stock OSC: **5/5** (43.6 steps) |
| B — 500 Hz Momentum DOB under stress | Done | Impedance + 500 Hz DOB: **100% (20/20)** vs Stock OSC: **40% (8/20)** & Impedance (no DOB): **45% (9/20)** |

Limits: simulation only (fixed-base Franka Panda Lift in MuJoCo, without hardware joint-torque sensor noise or control-loop latency); BC-RNN evaluations run `N=5` identical episode seeds per stress case under the pinned Colab environment above.
