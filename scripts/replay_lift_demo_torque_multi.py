"""Multi-episode Lift demo torque ablation + simple plot."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import h5py, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from act_controls.franka_lift import ee_pos, joint_state, make_lift
from act_controls.metrics import track_stats
from act_controls.torque_plant import clip_tau, gravity_torques, pack_torque_action, pd_torques

DEMO = ROOT / "data" / "lift_ph" / "lift_ph_low_dim.hdf5"

def load_ep(f, ep):
    grp = f[f"data/{ep}"]
    q = np.asarray(grp["obs"]["robot0_joint_pos"], dtype=float)
    actions = np.asarray(grp["actions"], dtype=float)
    T = min(len(q), len(actions))
    return q[:T], actions[:T, -1]

def roll(mode, q_des, grips):
    env = make_lift("JOINT_TORQUE", control_freq=20, horizon=max(len(q_des)+10, 50))
    env.reset()
    try:
        env.robots[0].set_robot_joint_positions(q_des[0]); env.sim.forward()
    except Exception:
        pass
    qs, qds, taus = [], [], []
    for t in range(len(q_des)):
        q, qd = joint_state(env)
        tau = pd_torques(q, qd, q_des[t])
        if mode == "gcomp_pd":
            tau = gravity_torques(env) + tau
        tau = clip_tau(tau, 40.0)
        env.step(pack_torque_action(tau, grip=float(grips[t])))
        qs.append(q); qds.append(q_des[t]); taus.append(tau)
    env.close()
    return track_stats(np.asarray(qs), np.asarray(qds), tau=np.asarray(taus)).as_dict()

def main(n_eps=5):
    rows = {"pd": [], "gcomp_pd": []}
    with h5py.File(DEMO, "r") as f:
        eps = sorted(f["data"].keys())[:n_eps]
        for ep in eps:
            q, g = load_ep(f, ep)
            for mode in rows:
                s = roll(mode, q, g); s["ep"] = ep; rows[mode].append(s)
                print(ep, mode, "q_rmse", round(s["q_rmse"], 4))
    summary = {
        mode: {
            "n": len(vals),
            "q_rmse_mean": float(np.mean([v["q_rmse"] for v in vals])),
            "q_rmse_std": float(np.std([v["q_rmse"] for v in vals])),
            "tau_rms_mean": float(np.mean([v["tau_rms"] for v in vals])),
        }
        for mode, vals in rows.items()
    }
    summary["gate_ok"] = summary["gcomp_pd"]["q_rmse_mean"] < summary["pd"]["q_rmse_mean"]
    out = ROOT / "results" / "lift_demo_torque_multi.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    # plot
    fig, ax = plt.subplots(figsize=(5, 3.2))
    labels = ["pd (absent)", "gcomp_pd (present)"]
    means = [summary["pd"]["q_rmse_mean"], summary["gcomp_pd"]["q_rmse_mean"]]
    stds = [summary["pd"]["q_rmse_std"], summary["gcomp_pd"]["q_rmse_std"]]
    ax.bar(labels, means, yerr=stds, color=["#8c8c8c", "#2a6f97"], capsize=4)
    ax.set_ylabel("joint track RMSE (rad)")
    ax.set_title(f"Lift demo torque ablation (N={n_eps})")
    fig.tight_layout()
    png = ROOT / "results" / "lift_demo_torque_multi.png"
    fig.savefig(png, dpi=140); plt.close()
    print(json.dumps(summary, indent=2))
    print("wrote", out, png)
    return 0 if summary["gate_ok"] else 2

if __name__ == "__main__":
    raise SystemExit(main())
