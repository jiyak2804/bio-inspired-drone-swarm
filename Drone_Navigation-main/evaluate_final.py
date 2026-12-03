"""
evaluate_final.py  --  Stage 8 final evaluation
================================================
Runs full 2000-step missions for ten setups on the SAME random seeds and writes
tables + charts to results/stage8/.

  Setup                      policy             safety layer        FA/RA blend
  S7-oracle  a=0, 0.35             Stage 7 (2.38M)  perfect knowledge   <- how Stage 7 was reported
  S7-lidar   a=0, 0.1, 0.2, 0.35   Stage 7 (2.38M)  LiDAR (deployable)  <- fair baseline
  S8-sensor  a=0, 0.1, 0.2, 0.35   Stage 8 sensors  LiDAR (deployable)  <- final system (best a)

The blend weight a is swept because inference-time blending with a policy
that never saw the plan during training can hurt: in tests a=0.1 kept ~99.5 %
coverage while a=0.35 dropped it to ~93 %.

Mission loop is the same as src/visualize_multi_drone_hierarchical.py (Firefly
plan at start, Raven replan every 150 steps, waypoint blending, noise-free
policy observation built from the real environment state).

Usage:
    python evaluate_final.py                    # 10 setups x 10 seeds, 8 workers (~5-10 min)
    python evaluate_final.py --seeds 3 --workers 4
    python evaluate_final.py --only S7          # Stage 7 setups only
"""

import argparse
import builtins
import csv
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

OUT = os.path.join(ROOT, "results", "stage8")
S7_MODEL = os.path.join(ROOT, "models", "ppo_multi_drone_final.zip")
S7_VEC = os.path.join(ROOT, "models", "multi_drone_vecnorm.pkl")
S8_MODEL = os.path.join(ROOT, "models", "sensor_ppo", "best_model", "best_model.zip")
S8_VEC = os.path.join(ROOT, "models", "sensor_ppo", "best_model", "vecnormalize.pkl")
S8F_MODEL = os.path.join(ROOT, "models", "sensor_ppo", "sensor_ppo_final.zip")         # last model of the run
S8F_VEC = os.path.join(ROOT, "models", "sensor_ppo", "sensor_ppo_vecnorm_final.pkl")
S8S_MODEL = os.path.join(ROOT, "models", "sensor_ppo_scratch", "best_model", "best_model.zip")   # from-scratch run
S8S_VEC = os.path.join(ROOT, "models", "sensor_ppo_scratch", "best_model", "vecnormalize.pkl")

SETUPS = [  # name, policy, safety, alpha
    ("S7-oracle a=0",    "s7", "oracle", 0.0),
    ("S7-oracle a=0.35", "s7", "oracle", 0.35),
    ("S7-lidar a=0",     "s7", "lidar",  0.0),
    ("S7-lidar a=0.1",   "s7", "lidar",  0.1),
    ("S7-lidar a=0.2",   "s7", "lidar",  0.2),
    ("S7-lidar a=0.35",  "s7", "lidar",  0.35),
    ("S8-sensor a=0",    "s8", "lidar",  0.0),
    ("S8-sensor a=0.1",  "s8", "lidar",  0.1),
    ("S8-sensor a=0.2",  "s8", "lidar",  0.2),
    ("S8-sensor a=0.35", "s8", "lidar",  0.35),
    ("S8-last a=0",      "s8f", "lidar", 0.0),   # last model when training stopped
    ("S8-last a=0.1",    "s8f", "lidar", 0.1),
    ("S8-scratch a=0",   "s8s", "lidar", 0.0),   # Stage 8 trained from zero (kept for the record)
]
REPLAN_INTERVAL, N_WP_FA, N_WP_RA, WP_ADVANCE = 150, 12, 8, 3.5
CURVE_EVERY = 10
REPLAN_MODE = os.environ.get("REPLAN_MODE", "stage7")  # "stage7" (original) or "fixed"

_cache = {}


def _quiet():
    builtins.print = lambda *a, **k: None


def _load(policy):
    if policy in _cache:
        return _cache[policy]
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from multi_drone_coverage_env import MultiDroneCoverageEnv
    from sensor_drone_env import SensorDroneCoverageEnv
    if policy == "s7":
        model = PPO.load(S7_MODEL, device="cpu")
        venv = DummyVecEnv([lambda: MultiDroneCoverageEnv(n_drones=6)])
        vec = VecNormalize.load(S7_VEC, venv)
    else:
        mp, vp = {"s8": (S8_MODEL, S8_VEC), "s8f": (S8F_MODEL, S8F_VEC), "s8s": (S8S_MODEL, S8S_VEC)}[policy]
        model = PPO.load(mp, device="cpu")
        venv = DummyVecEnv([lambda: SensorDroneCoverageEnv(n_drones=6, sensor_obs=True)])
        vec = VecNormalize.load(vp, venv)
    vec.training, vec.norm_reward = False, False
    _cache[policy] = (model, vec)
    return model, vec


def _policy_obs(env, policy):
    from visualize_multi_drone_hierarchical import _build_real_obs
    base = _build_real_obs(env).reshape(env.n_drones, 14)
    if policy in ("s8", "s8f", "s8s"):
        base = np.concatenate([base, env.sensor_features()], axis=1)
    return base.reshape(1, -1).astype(np.float32)


def run_episode(job):
    name, policy, safety, alpha, seed, max_steps = job
    _quiet()
    import torch
    from sensor_drone_env import SensorDroneCoverageEnv
    from visualize_multi_drone_hierarchical import _waypoint_action

    torch.set_num_threads(1)
    model, vec = _load(policy)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = SensorDroneCoverageEnv(n_drones=6, sensor_obs=(policy in ("s8", "s8f", "s8s")), safety_mode=safety,
                                 prox_weight=0.0, randomize_static=False)
    env.reset()
    n = env.n_drones

    waypoints, ra = None, None
    if alpha > 0:
        from fa_coverage import FireflyPlanner
        from ra_coverage import RavenReplanner
        fa = FireflyPlanner(n_drones=n, n_waypoints=N_WP_FA, n_fireflies=25, max_iter=40)
        fa.optimize(verbose=False)
        waypoints = fa.get_best_waypoints()
        ra = RavenReplanner(n_drones=n, max_iter=25)
    wp_idx = np.zeros(n, dtype=int)

    curve, t90, t95, info = [], None, None, {}
    t0 = time.time()
    for step in range(max_steps):
        if ra is not None and step > 0 and step % REPLAN_INTERVAL == 0:
            try:
                new_wp = ra.replan(current_positions=env.positions.copy(),
                                   coverage_grid=env.coverage_grid.copy(),
                                   n_remaining_waypoints=N_WP_RA)
                if REPLAN_MODE == "stage7":   # original merge (keeps visited points, truncates to 12)
                    waypoints = np.concatenate([waypoints[:, :wp_idx.min()], new_wp], axis=1)[:, :N_WP_FA]
                    wp_idx = np.clip(wp_idx, 0, waypoints.shape[1] - 1)
                else:                          # corrected: Raven's plan becomes the remaining route
                    waypoints = new_wp
                    wp_idx = np.zeros(n, dtype=int)
            except Exception:
                pass
        obs = vec.normalize_obs(_policy_obs(env, policy))
        act, _ = model.predict(obs, deterministic=True)
        act = np.asarray(act).flatten()
        if alpha > 0:
            wp_act = _waypoint_action(env.positions, waypoints, wp_idx, max_speed=env.max_speed, n_drones=n)
            act = np.clip((1.0 - alpha) * act + alpha * wp_act, -1.0, 1.0)
        _, _, term, trunc, info = env.step(act)
        if waypoints is not None:
            for i in range(n):
                k = min(wp_idx[i], waypoints.shape[1] - 1)
                if np.linalg.norm(env.positions[i] - waypoints[i, k]) < WP_ADVANCE:
                    wp_idx[i] = min(wp_idx[i] + 1, waypoints.shape[1] - 1)
        cov = info["coverage_pct"]
        if t90 is None and cov >= 90: t90 = step + 1
        if t95 is None and cov >= 95: t95 = step + 1
        if step % CURVE_EVERY == 0:
            curve.append(cov)
        if term or trunc:
            break
    while len(curve) < max_steps // CURVE_EVERY:      # finished early -> hold final value
        curve.append(info["coverage_pct"])

    return dict(setup=name, policy=policy, safety=safety, alpha=alpha, seed=seed,
                steps=info["step"], coverage_pct=round(info["coverage_pct"], 3),
                steps_to_90=t90 or "", steps_to_95=t95 or "",
                total_collisions=info["total_collisions"], obstacle_hits=info["obstacle_hits"],
                separation_breaches=info["separation_breaches"], safety_overrides=info["safety_overrides"],
                path_length_m=round(info["total_path_length"], 1),
                battery_used=round(info["total_battery_used"], 1),
                runtime_s=round(time.time() - t0, 1), curve=curve)


# ----------------------------------------------------------------------------- reporting
COLORS = {"S7-oracle": "#9c9c9c", "S7-lidar": "#f47230", "S8-sensor": "#257de0", "S8-last": "#00b894", "S8-scratch": "#6a4ce2"}
LABELS = {"S7-oracle": "Stage 7, perfect-knowledge safety", "S7-lidar": "Stage 7, LiDAR safety",
          "S8-sensor": "Stage 8 sensor PPO (warm start), LiDAR safety",
          "S8-last": "Stage 8 sensor PPO (last model of the run)",
          "S8-scratch": "Stage 8 sensor PPO trained from zero"}
METRICS = ["coverage_pct", "steps_to_95", "total_collisions", "obstacle_hits",
           "separation_breaches", "safety_overrides", "path_length_m", "battery_used"]


def summarise(rows, setups):
    summary = []
    for name, *_ in setups:
        rs = [r for r in rows if r["setup"] == name]
        if not rs:
            continue
        s = {"setup": name, "episodes": len(rs)}
        for m in METRICS:
            vals = [float(r[m]) for r in rs if r[m] != ""]
            s[m + "_mean"] = round(float(np.mean(vals)), 2) if vals else ""
            s[m + "_std"] = round(float(np.std(vals)), 2) if vals else ""
            if m == "steps_to_95":
                s["reached_95"] = f"{len(vals)}/{len(rs)}"
        summary.append(s)
    return summary


def write_outputs(rows, setups, seeds):
    os.makedirs(OUT, exist_ok=True)
    keys = [k for k in rows[0] if k != "curve"]
    with open(os.path.join(OUT, "eval_episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: r[k] for k in keys})
    summary = summarise(rows, setups)
    with open(os.path.join(OUT, "eval_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)

    def pm(s, m, d=1):
        if s[m + "_mean"] == "": return "n/a"
        return f"{s[m + '_mean']:.{d}f} ± {s[m + '_std']:.{d}f}"
    lines = [f"# Stage 8 final evaluation ({len(seeds)} seeds per setup: {', '.join(map(str, seeds))})", "",
             "Mean ± std over seeds. Lower is better for everything except coverage.", "",
             "| Setup | Coverage % | Steps to 95 % (reached) | Obstacle hits | Drone-drone breaches | Safety overrides | Total 'collisions' | Path (m) | Battery |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['setup']} | {pm(s,'coverage_pct',2)} | {pm(s,'steps_to_95',0)} ({s['reached_95']}) | "
                     f"{pm(s,'obstacle_hits')} | {pm(s,'separation_breaches')} | {pm(s,'safety_overrides')} | "
                     f"{pm(s,'total_collisions')} | {pm(s,'path_length_m',0)} | {pm(s,'battery_used',0)} |")
    lines += ["", "- S7 = Stage 7 policy (2.38M steps, 84 inputs). S8 = Stage 8 policy (156 inputs incl. LiDAR, ultrasonic, accelerometer), warm-started from S7 and fine-tuned. S8-sensor = best model by the training-time evaluation; S8-last = model when training stopped. S8-scratch = Stage 8 trained from zero (first attempt).",
              "- oracle = avoidance override uses perfect obstacle knowledge (how Stage 7 was trained and reported).",
              "- lidar = override triggered by the simulated LiDAR (< 1.17 m), the only option on a real drone / in ROS 2.",
              "- a = FA/RA blend weight (0 = pure PPO, 0.35 = PPO + Firefly + Raven).",
              "- 'Total collisions' = obstacle hits + drone-drone separation breaches (< 1.8 m), the Stage 7 definition."]
    open(os.path.join(OUT, "eval_summary.md"), "w").write("\n".join(lines) + "\n")
    np.savez(os.path.join(OUT, "coverage_curves.npz"),
             **{f"{r['setup']}|{r['seed']}": np.array(r["curve"]) for r in rows})
    charts(rows, setups)
    print("\n".join(lines))


def charts(rows, setups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fam = lambda name: name.split(" ")[0]

    # 1) coverage over time, one panel per alpha
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, alpha in zip(axes, (0.0, 0.1)):
        for name, pol, saf, a in setups:
            if a != alpha: continue
            cs = [r["curve"] for r in rows if r["setup"] == name]
            if not cs: continue
            m = np.mean(np.array(cs), axis=0)
            x = np.arange(len(m)) * CURVE_EVERY
            ax.plot(x, m, color=COLORS[fam(name)], lw=2, label=LABELS[fam(name)])
            ax.annotate(f"{m[-1]:.1f}%", (x[-1], m[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color="#191919")
        ax.set_title("Pure PPO (α = 0)" if alpha == 0 else f"PPO + Firefly + Raven (α = {alpha})", fontsize=11, loc="left")
        ax.set_xlabel("Mission step"); ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_ylim(0, 102)
    axes[0].set_ylabel("Area covered (%)")
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Coverage over the mission (mean over seeds)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "coverage_over_time.png"), dpi=150); plt.close(fig)

    # 2) safety breakdown: three small panels, bars per setup
    summ = summarise(rows, setups)
    names = [s["setup"] for s in summ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (m, title) in zip(axes, [("obstacle_hits", "Obstacle hits"),
                                     ("separation_breaches", "Drone-drone breaches (< 1.8 m)"),
                                     ("safety_overrides", "Emergency overrides used")]):
        vals = [s[m + "_mean"] for s in summ]; errs = [s[m + "_std"] for s in summ]
        y = np.arange(len(names))
        ax.barh(y, vals, xerr=errs, color=[COLORS[fam(n)] for n in names], height=0.6,
                error_kw=dict(ecolor="#666666", lw=1, capsize=3))
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:.0f}", (v, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_yticks(y); ax.set_yticklabels(names if ax is axes[0] else [""] * len(names))
        ax.set_xlim(0, max(1.0, max(v + e for v, e in zip(vals, errs)) * 1.15))
        ax.invert_yaxis(); ax.set_title(title, fontsize=11, loc="left"); ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    fig.suptitle("Safety per mission (mean ± std over seeds, lower is better)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "safety_breakdown.png"), dpi=150); plt.close(fig)

    # 3) blend-weight sweep: how much FA/RA guidance helps or hurts
    fams = [f for f in ("S7-lidar", "S8-sensor") if any(n.startswith(f) for n in names)]
    if fams:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, (m, title) in zip(axes, [("coverage_pct", "Final coverage (%)"),
                                         ("steps_to_95", "Steps to reach 95 % coverage"),
                                         ("separation_breaches", "Drone-drone breaches")]):
            drawn = False
            for f in fams:
                pts = sorted((float(s["setup"].split("a=")[1]), s[m + "_mean"]) for s in summ
                             if s["setup"].startswith(f) and s[m + "_mean"] != "")
                if not pts: continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=COLORS[f], lw=2, ms=6, label=LABELS[f])
                drawn = True
            if not drawn:
                ax.text(0.5, 0.5, "not reached in any run", transform=ax.transAxes, ha="center", color="#666666")
            ax.set_title(title, fontsize=11, loc="left"); ax.set_xlabel("Blend weight α (0 = pure PPO)")
            ax.set_xticks([0, 0.1, 0.2, 0.35]); ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, fontsize=9, loc="upper right", ncol=2)
        fig.suptitle("Effect of Firefly + Raven guidance (mean over seeds)", x=0.01, ha="left",
                     fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(OUT, "alpha_sweep.png"), dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--only", choices=["S7", "S8"], default=None)   # S8 also matches S8-scratch
    a = ap.parse_args()

    setups = [s for s in SETUPS if a.only is None or s[0].startswith(a.only)]
    if not os.path.exists(S8_MODEL):
        print(f"[note] {S8_MODEL} not found -> skipping Stage 8 setups")
        setups = [s for s in setups if s[1] != "s8"]
    if not os.path.exists(S8S_MODEL):
        setups = [s for s in setups if s[1] != "s8s"]
    if not os.path.exists(S8F_MODEL):
        setups = [s for s in setups if s[1] != "s8f"]
    seeds = list(range(100, 100 + a.seeds))
    jobs = [(n, p, s, al, sd, a.steps) for (n, p, s, al) in setups for sd in seeds]
    print(f"[eval] {len(setups)} setups x {len(seeds)} seeds = {len(jobs)} missions, {a.workers} workers")
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(run_episode, jobs):
            rows.append(r)
            print(f"  [{len(rows):2d}/{len(jobs)}] {r['setup']:17s} seed {r['seed']}: coverage {r['coverage_pct']:.2f}% "
                  f"| obstacle hits {r['obstacle_hits']} | breaches {r['separation_breaches']} "
                  f"| overrides {r['safety_overrides']} | {r['runtime_s']}s", flush=True)
    order = {n: i for i, (n, *_) in enumerate(setups)}
    rows.sort(key=lambda r: (order[r["setup"]], r["seed"]))
    print(f"[eval] done in {(time.time() - t0) / 60:.1f} min\n")
    write_outputs(rows, setups, seeds)
    print(f"\n[saved] {OUT}/eval_summary.md, eval_episodes.csv, coverage_over_time.png, safety_breakdown.png, alpha_sweep.png")


if __name__ == "__main__":
    main()
