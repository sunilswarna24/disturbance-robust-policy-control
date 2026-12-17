"""#3 parallel: disturbance + τ-limit ablation on Lift demo joint tracking.

Modes:
  pd / gcomp_pd
  ± EE wrench mid-traj
  ± TorqueLimiter (tight tau_max)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from act_controls.franka_lift import (
    apply_ee_force,
    clear_ee_force,
    joint_state,
    make_lift,
)
from act_controls.limits import LimitConfig, TorqueLimiter
from act_controls.metrics import track_stats
from act_controls.torque_plant import gravity_torques, pack_torque_action, pd_torques

DEMO = ROOT / "data" / "lift_ph" / "lift_ph_low_dim.hdf5"
FORCE = np.array([20.0, 0.0, -25.0])  # N, world


def _load(f, ep: str):
    grp = f[f"data/{ep}"]
    q = np.asarray(grp["obs"]["robot0_joint_pos"], dtype=float)
    actions = np.asarray(grp["actions"], dtype=float)
    T = min(len(q), len(actions))
    return q[:T], actions[:T, -1]


def _roll(
    mode: str,
    q_des: np.ndarray,
    grips: np.ndarray,
    *,
    disturb: bool,
    tau_max: float,
    rate_limit: bool,
) -> dict:
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=max(len(q_des) + 10, 50))
    env.reset()
    try:
        env.robots[0].set_robot_joint_positions(q_des[0])
        env.sim.forward()
    except Exception:
        pass

    dt = 1.0 / 20.0
    lim = TorqueLimiter(7, LimitConfig(tau_max=tau_max, dtau_max=800.0 if rate_limit else 1e9))
    lim.reset()
    # seed limiter at first gravity/PD sample so rate limit doesn't starve
    q0, qd0 = joint_state(env)
    tau0 = pd_torques(q0, qd0, q_des[0])
    if mode == "gcomp_pd":
        tau0 = gravity_torques(env) + tau0
    lim._prev = np.clip(tau0, -tau_max, tau_max)

    mid0 = max(len(q_des) // 3, 1)
    mid1 = min(mid0 + max(len(q_des) // 10, 2), len(q_des) - 1)

    qs, qds, taus, e_peak_dist = [], [], [], 0.0
    for t in range(len(q_des)):
        if disturb and mid0 <= t < mid1:
            apply_ee_force(env, FORCE)
        else:
            clear_ee_force(env)

        q, qd = joint_state(env)
        tau = pd_torques(q, qd, q_des[t])
        if mode == "gcomp_pd":
            tau = gravity_torques(env) + tau
        tau = lim.apply(tau, dt)
        env.step(pack_torque_action(tau, grip=float(grips[t])))
        q_post, _ = joint_state(env)
        qs.append(q_post)
        qds.append(q_des[t])
        taus.append(tau)
        if disturb and mid0 <= t < mid1:
            e_peak_dist = max(e_peak_dist, float(np.linalg.norm(q_des[t] - q_post)))

    clear_ee_force(env)
    env.close()
    stats = track_stats(np.asarray(qs), np.asarray(qds), tau=np.asarray(taus))
    return {
        "mode": mode,
        "disturb": disturb,
        "tau_max": tau_max,
        "rate_limit": rate_limit,
        "e_peak_disturb": e_peak_dist if disturb else None,
        **stats.as_dict(),
    }


def main(n_eps: int = 3) -> int:
    if not DEMO.exists():
        print(f"missing {DEMO}", file=sys.stderr)
        return 1

    configs = [
        ("pd", False, 40.0, True),
        ("gcomp_pd", False, 40.0, True),
        ("pd", True, 40.0, True),
        ("gcomp_pd", True, 40.0, True),
        ("gcomp_pd", True, 15.0, True),  # tight limits under disturb
        ("gcomp_pd", True, 40.0, False),  # no rate limit
    ]

    rows = []
    with h5py.File(DEMO, "r") as f:
        eps = sorted(f["data"].keys())[:n_eps]
        for ep in eps:
            q, g = _load(f, ep)
            for mode, disturb, tau_max, rate_limit in configs:
                r = _roll(mode, q, g, disturb=disturb, tau_max=tau_max, rate_limit=rate_limit)
                r["ep"] = ep
                rows.append(r)
                print(
                    ep,
                    mode,
                    f"dist={disturb}",
                    f"τmax={tau_max}",
                    "q_rmse",
                    round(r["q_rmse"], 4),
                    "e_peak_d",
                    r["e_peak_disturb"],
                )

    def key(r):
        return (r["mode"], r["disturb"], r["tau_max"], r["rate_limit"])

    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)

    summary = {}
    for k, vals in groups.items():
        mode, disturb, tau_max, rate_limit = k
        name = f"{mode}|dist={int(disturb)}|tmax={tau_max}|rate={int(rate_limit)}"
        summary[name] = {
            "n": len(vals),
            "q_rmse_mean": float(np.mean([v["q_rmse"] for v in vals])),
            "q_rmse_std": float(np.std([v["q_rmse"] for v in vals])),
            "tau_rms_mean": float(np.mean([v["tau_rms"] for v in vals])),
            "e_peak_disturb_mean": float(
                np.mean([v["e_peak_disturb"] for v in vals if v["e_peak_disturb"] is not None] or [np.nan])
            ),
        }

    # Gate: under disturbance, gcomp_pd beats pd on q_rmse
    pd_d = summary.get("pd|dist=1|tmax=40.0|rate=1")
    gc_d = summary.get("gcomp_pd|dist=1|tmax=40.0|rate=1")
    gate_ok = bool(
        pd_d and gc_d and gc_d["q_rmse_mean"] < pd_d["q_rmse_mean"]
    )

    report = {"summary": summary, "rows": rows, "gate_ok": gate_ok, "force_N": FORCE.tolist()}
    out = ROOT / "results" / "lift_disturb_limits.json"
    out.write_text(json.dumps(report, indent=2))

    # Plot: q_rmse by condition
    labels = [
        "pd",
        "gcomp",
        "pd+dist",
        "gcomp+dist",
        "gcomp+dist\nτmax=15",
    ]
    keys = [
        "pd|dist=0|tmax=40.0|rate=1",
        "gcomp_pd|dist=0|tmax=40.0|rate=1",
        "pd|dist=1|tmax=40.0|rate=1",
        "gcomp_pd|dist=1|tmax=40.0|rate=1",
        "gcomp_pd|dist=1|tmax=15.0|rate=1",
    ]
    means = [summary[k]["q_rmse_mean"] for k in keys]
    stds = [summary[k]["q_rmse_std"] for k in keys]
    colors = ["#8c8c8c", "#2a6f97", "#8c8c8c", "#2a6f97", "#c45c26"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(labels, means, yerr=stds, color=colors, capsize=3)
    ax.set_ylabel("joint track RMSE (rad)")
    ax.set_title(f"Lift demo: disturbance + τ limits (N={n_eps})")
    fig.tight_layout()
    png = ROOT / "results" / "lift_disturb_limits.png"
    fig.savefig(png, dpi=140)
    plt.close()

    print(json.dumps({"summary": summary, "gate_ok": gate_ok}, indent=2))
    print(f"wrote {out} {png}")
    return 0 if gate_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
