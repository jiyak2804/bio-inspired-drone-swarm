"""
visualize_sensors.py  --  Stage 8 mission video WITH the sensors drawn
======================================================================
Runs one full mission with the Stage 8 sensor-aware PPO (+ Firefly + Raven
blending) and renders:
  * map: coverage, obstacles at cruise altitude, moving obstacles, drones
  * every drone's LiDAR returns (8 sectors) as rays -- red when closer than 2 m
  * forward ultrasonic beam (yellow)
  * a red ring on a drone whenever the LiDAR emergency override fires
  * side panels: drone 1's live LiDAR "radar", coverage curve, safety counters

Usage:
    python visualize_sensors.py                       # alpha 0.1, seed 100, full mission
    python visualize_sensors.py --alpha 0 --seed 101
    python visualize_sensors.py --policy s8f          # last model of the Stage 8 run
    python visualize_sensors.py --policy s7           # Stage 7 policy (LiDAR safety) for comparison
Output: models/sensor_ppo_mission.mp4 (GIF if ffmpeg is missing)
"""

import argparse
import builtins
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

LIDAR_ALERT = 2.0


def run_mission(policy, alpha, seed, max_steps, skip):
    import torch
    import evaluate_final as E
    from sensor_drone_env import SensorDroneCoverageEnv, LIDAR_MAX
    from visualize_multi_drone_hierarchical import _waypoint_action

    model, vec = E._load(policy)
    np.random.seed(seed); torch.manual_seed(seed)
    env = SensorDroneCoverageEnv(n_drones=6, sensor_obs=(policy in ("s8", "s8f")), safety_mode="lidar",
                                 prox_weight=0.0, randomize_static=False)
    env.reset()
    n = env.n_drones
    waypoints, ra = None, None
    if alpha > 0:
        from fa_coverage import FireflyPlanner
        from ra_coverage import RavenReplanner
        _p = builtins.print; builtins.print = lambda *a, **k: None
        fa = FireflyPlanner(n_drones=n, n_waypoints=E.N_WP_FA, n_fireflies=25, max_iter=40)
        fa.optimize(verbose=False); waypoints = fa.get_best_waypoints()
        ra = RavenReplanner(n_drones=n, max_iter=25)
        builtins.print = _p
    wp_idx = np.zeros(n, dtype=int)

    frames, cov_hist, paths = [], [], [[] for _ in range(n)]
    prev_over = env.override_count.copy()
    for step in range(max_steps):
        if ra is not None and step > 0 and step % E.REPLAN_INTERVAL == 0:
            _p = builtins.print; builtins.print = lambda *a, **k: None
            try:
                new_wp = ra.replan(current_positions=env.positions.copy(), coverage_grid=env.coverage_grid.copy(),
                                   n_remaining_waypoints=E.N_WP_RA)
                waypoints = np.concatenate([waypoints[:, :wp_idx.min()], new_wp], axis=1)[:, :E.N_WP_FA]
                wp_idx = np.clip(wp_idx, 0, waypoints.shape[1] - 1)
            except Exception:
                pass
            builtins.print = _p
        obs = vec.normalize_obs(E._policy_obs(env, policy))
        act, _ = model.predict(obs, deterministic=True)
        act = np.asarray(act).flatten()
        if alpha > 0:
            wp_act = _waypoint_action(env.positions, waypoints, wp_idx, max_speed=env.max_speed, n_drones=n)
            act = np.clip((1 - alpha) * act + alpha * wp_act, -1, 1)
        _, _, term, trunc, info = env.step(act)
        if waypoints is not None:
            for i in range(n):
                k = min(wp_idx[i], waypoints.shape[1] - 1)
                if np.linalg.norm(env.positions[i] - waypoints[i, k]) < E.WP_ADVANCE:
                    wp_idx[i] = min(wp_idx[i] + 1, waypoints.shape[1] - 1)
        fired = env.override_count - prev_over; prev_over = env.override_count.copy()
        cov_hist.append(info["coverage_pct"])
        for i in range(n):
            paths[i].append(env.positions[i, :2].copy())
        if step % skip == 0 or term or trunc:
            frames.append(dict(step=step + 1, pos=env.positions.copy(), cov=env.coverage_grid.copy(),
                               lidar=env.lidar.copy(), ultra=env.ultra.copy(), fired=fired > 0,
                               dyn=np.array(env.dyn.positions) if env.dyn.positions else np.zeros((0, 3)),
                               coverage=info["coverage_pct"], hits=info["obstacle_hits"],
                               breaches=info["separation_breaches"], overrides=info["safety_overrides"]))
        if step % 200 == 0:
            print(f"  step {step:4d} | coverage {info['coverage_pct']:5.1f}% | overrides {info['safety_overrides']}")
        if term or trunc:
            break
    obstacles_xy = np.argwhere(env.static[:, :, int(env.CRUISE_Z)]) + 0.5
    return env, frames, cov_hist, paths, obstacles_xy, LIDAR_MAX


def render(env, frames, cov_hist, paths, obst, lidar_max, out, fps, policy, alpha):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.gridspec import GridSpec
    from multi_drone_coverage_env import DRONE_COLORS, RECHARGE_STATIONS_XY

    GX, GY = env.GX, env.GY
    sect_ang = -math.pi + (np.arange(8) + 0.5) * (math.pi / 4)
    rs = np.array(RECHARGE_STATIONS_XY, float) + 0.5
    from matplotlib.colors import ListedColormap
    cov_cmap = ListedColormap(["#1b1b33", "#2e7d4f"])   # uncovered, covered
    title = (f"Stage 8: sensor-aware PPO" if policy in ("s8", "s8f") else "Stage 7 PPO") + \
            (f" + Firefly + Raven (α = {alpha})" if alpha > 0 else " (pure PPO)")

    fig = plt.figure(figsize=(16, 9), facecolor="#0d0d1a")
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.55, 1], hspace=0.45, wspace=0.12,
                  left=0.04, right=0.97, top=0.86, bottom=0.06)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_rad = fig.add_subplot(gs[0:2, 1], projection="polar")
    ax_cov = fig.add_subplot(gs[2, 1])
    fig.suptitle(title, color="white", fontsize=15, fontweight="bold", x=0.04, y=0.97, ha="left")
    txt = dict(color="white")

    def draw(k):
        f = frames[k]
        # ---------------- map
        ax_map.clear(); ax_map.set_facecolor("#131328")
        ax_map.imshow(f["cov"].T.astype(float), origin="lower", cmap=cov_cmap, vmin=0, vmax=1,
                      extent=[0, GX, 0, GY], interpolation="nearest")
        ax_map.scatter(obst[:, 0], obst[:, 1], s=9, marker="s", c="#c8a26b", edgecolors="none", zorder=2)
        ax_map.scatter(rs[:, 0], rs[:, 1], s=90, marker="s", c="magenta", edgecolors="white", lw=0.8, zorder=3)
        if len(f["dyn"]):
            ax_map.scatter(f["dyn"][:, 0], f["dyn"][:, 1], s=40, c="royalblue", edgecolors="white", lw=0.5, zorder=3)
        for i in range(env.n_drones):
            p = f["pos"][i]
            tr = np.array(paths[i][:f["step"]])
            if len(tr) > 1:
                ax_map.plot(tr[-300:, 0], tr[-300:, 1], color=DRONE_COLORS[i], lw=0.8, alpha=0.5, zorder=3)
            for s in range(8):
                d = f["lidar"][i, s]
                if d < lidar_max - 1e-6:
                    close = d < LIDAR_ALERT
                    ax_map.plot([p[0], p[0] + d * math.cos(sect_ang[s])], [p[1], p[1] + d * math.sin(sect_ang[s])],
                                color="#ff4455" if close else "#cfd3ff", lw=1.6 if close else 0.6,
                                alpha=0.95 if close else 0.45, zorder=4)
            u = f["ultra"][i]
            ax_map.fill([p[0], p[0] + u * math.cos(0.17), p[0] + u * math.cos(-0.17)],
                        [p[1], p[1] + u * math.sin(0.17), p[1] + u * math.sin(-0.17)],
                        color="#ffd23f", alpha=0.45, zorder=4)
            ax_map.scatter(p[0], p[1], s=80, marker="^", c=DRONE_COLORS[i], edgecolors="white", lw=0.8, zorder=6)
            if f["fired"][i]:
                ax_map.scatter(p[0], p[1], s=330, facecolors="none", edgecolors="#ff4455", lw=2, zorder=7)
        ax_map.set_xlim(0, GX); ax_map.set_ylim(0, GY); ax_map.set_aspect("equal")
        ax_map.tick_params(colors="#9c9c9c", labelsize=8)
        ax_map.set_title(f"Step {f['step']:4d}   Coverage {f['coverage']:.1f}%   "
                         f"Obstacle hits {f['hits']}   Drone-drone breaches {f['breaches']}   "
                         f"Safety overrides {f['overrides']}", fontsize=10, loc="left", **txt)
        ax_map.text(1, -5.5, "LiDAR ray: grey = return, red = closer than 2 m   |   yellow = ultrasonic   |   "
                    "red ring = emergency override   |   tan = obstacles at cruise height   |   blue = moving obstacles   |   green = covered",
                    fontsize=8, color="#9c9c9c", clip_on=False)
        # ---------------- radar (drone 1)
        ax_rad.clear(); ax_rad.set_facecolor("#131328")
        vals = f["lidar"][0]
        ax_rad.bar(sect_ang, vals, width=math.pi / 4 * 0.9,
                   color=["#ff4455" if v < LIDAR_ALERT else ("#257de0" if v < lidar_max - 1e-6 else "#2a2a4a")
                          for v in vals], alpha=0.9, edgecolor="none")
        ax_rad.set_ylim(0, lidar_max); ax_rad.set_yticks([2, 6, 12]); ax_rad.set_yticklabels(["2 m", "6 m", "12 m"], fontsize=7, color="#9c9c9c")
        ax_rad.set_xticks(np.radians([0, 90, 180, 270])); ax_rad.set_xticklabels(["+x", "+y", "-x", "-y"], color="#9c9c9c", fontsize=8)
        ax_rad.grid(color="#3a3a6a")
        ax_rad.set_title(f"Drone 1 LiDAR (8 sectors) - what PPO sees   |   ultrasonic ahead: {f['ultra'][0]:.2f} m\n"
                         "blue = obstacle seen, red = closer than 2 m, dark = nothing within 12 m",
                         fontsize=9.5, pad=18, **txt)
        # ---------------- coverage curve
        ax_cov.clear(); ax_cov.set_facecolor("#131328")
        ax_cov.plot(np.arange(f["step"]), cov_hist[:f["step"]], color="#00b894", lw=1.8)
        ax_cov.set_xlim(0, max(len(cov_hist), 10)); ax_cov.set_ylim(0, 102)
        ax_cov.set_title("Area covered (%)", fontsize=10, loc="left", **txt)
        ax_cov.tick_params(colors="#9c9c9c", labelsize=8)
        for sp in ax_cov.spines.values(): sp.set_color("#3a3a6a")

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 // fps)
    try:
        anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=2400), dpi=100)
    except Exception as e:
        print(f"[video] ffmpeg unavailable ({e}) -> GIF")
        out = out.replace(".mp4", ".gif")
        anim.save(out, writer=PillowWriter(fps=fps), dpi=70)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["s7", "s8", "s8f"], default="s8",
                    help="s8 = best model, s8f = last model of the run, s7 = Stage 7")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--skip", type=int, default=4, help="render every Nth step")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()
    out = a.output or os.path.join(ROOT, "models", f"{'sensor_ppo' if a.policy in ('s8', 's8f') else 'stage7_lidar'}_mission.mp4")
    print(f"[mission] policy={a.policy} alpha={a.alpha} seed={a.seed}")
    env, frames, cov, paths, obst, lmax = run_mission(a.policy, a.alpha, a.seed, a.steps, a.skip)
    print(f"[mission] done: {frames[-1]['coverage']:.2f}% coverage, {frames[-1]['hits']} obstacle hits, "
          f"{frames[-1]['breaches']} breaches, {frames[-1]['overrides']} overrides. Rendering {len(frames)} frames ...")
    saved = render(env, frames, cov, paths, obst, lmax, out, a.fps, a.policy, a.alpha)
    print(f"[video] saved -> {saved}")


if __name__ == "__main__":
    main()
