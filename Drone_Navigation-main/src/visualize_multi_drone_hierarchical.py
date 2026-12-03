# src/visualize_multi_drone_hierarchical.py
"""
visualize_multi_drone_hierarchical.py
=======================================
Genuinely integrated PPO + Firefly (FA) + Raven Roosting (RA) mission
runner. Two real changes from the original visualize_multi_drone.py:

1. FIXED: PPO observation drift bug. The original script ran a SECOND,
   separately-randomized MultiDroneCoverageEnv purely to generate PPO's
   observations, while a DIFFERENT instance was the one actually
   visualized/scored. The two silently drifted apart (independent wind/
   obstacle/noise randomization per reset()), so PPO's decisions were
   based on a slightly different world than the one being measured.
   Fixed here by building PPO's observation directly from the real,
   single environment's actual state -- the same technique already
   proven correct in ppo_inference_node.py for the live ROS2 deployment.

2. NEW: real hierarchical integration. In the original script, FA/RA
   waypoints were computed but never actually influenced flight when a
   PPO model was loaded (PPO's raw action was used unmodified). Here,
   PPO's action is BLENDED with a waypoint-following vector toward
   FA's plan / RA's current replan target:

       final_action = clip((1 - BLEND_ALPHA) * ppo_action
                            + BLEND_ALPHA * waypoint_action, -1, 1)

   BLEND_ALPHA=0.0  -> pure PPO (reproduces the original 98.86%/216 run)
   BLEND_ALPHA=1.0  -> pure waypoint-following (no PPO influence)
   BLEND_ALPHA=0.35 -> default; PPO's learned reactive behaviour stays
                       dominant, nudged toward the FA/RA plan

   This is inference-time action blending, NOT the policy learning to
   use the plan (that would require retraining with an augmented
   observation space -- a separate, larger undertaking). Documented
   here explicitly so results are described accurately.

Usage:
    python src/visualize_multi_drone_hierarchical.py --blend-alpha 0.35
    python src/visualize_multi_drone_hierarchical.py --blend-alpha 0.0   # pure-PPO baseline, for comparison
"""

import os
import sys
import argparse
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from collections import deque

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

from multi_drone_coverage_env import MultiDroneCoverageEnv, DRONE_COLORS

REPLAN_INTERVAL = 150
N_WAYPOINTS_FA = 12
N_WAYPOINTS_RA = 8
MODEL_PATH = os.path.join(SRC_DIR, "..", "models", "ppo_multi_drone_final.zip")
VEC_PATH = os.path.join(SRC_DIR, "..", "models", "multi_drone_vecnorm.pkl")
DEFAULT_VIDEO_OUT = os.path.join(SRC_DIR, "..", "models", "drone_coverage_hierarchical.mp4")
FA_WP_PATH = os.path.join(SRC_DIR, "..", "dataset", "fa_waypoints.npy")


# ==========================================================================
def _try_load_ppo():
    """Load PPO model + VecNormalize stats ONLY -- no parallel env this
    time. Returns (model, vec_normalize_or_None)."""
    if not os.path.exists(MODEL_PATH):
        print("[INFO] PPO model not found -- using pure waypoint-following controller")
        return None, None
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
        model = PPO.load(MODEL_PATH, device="cpu")
        vec_normalize = None
        if os.path.exists(VEC_PATH):
            # A throwaway env purely to satisfy VecNormalize.load's wrapper
            # requirement -- never stepped, only used to hold the loaded
            # running mean/var statistics for normalize_obs().
            dummy_env = DummyVecEnv([lambda: MultiDroneCoverageEnv(n_drones=6)])
            vec_normalize = VecNormalize.load(VEC_PATH, dummy_env)
            vec_normalize.training = False
            vec_normalize.norm_reward = False
        print("[INFO] PPO model loaded [OK] (single real-env observation path)")
        return model, vec_normalize
    except Exception as e:
        print(f"[WARN] Could not load PPO: {e} -- using waypoint controller")
        return None, None


def _build_real_obs(env):
    """Build the 14-per-drone observation DIRECTLY from the real env's
    actual current state -- matches MultiDroneCoverageEnv._get_obs()
    exactly, but called externally so there is only ONE environment in
    this script, eliminating the dual-env drift bug described above."""
    centroid = env.positions.mean(axis=0)
    cov_ratio = env.coverage_ratio()
    parts = []
    for i in range(env.n_drones):
        pos_n = env.positions[i] / np.array([env.GX, env.GY, env.GZ], dtype=float)
        vel_n = env.velocities[i] / (env.max_speed + 1e-9)
        bat_n = np.array([env.batteries[i] / env.battery_capacity])
        cov_n = np.array([cov_ratio])
        rel_c = (env.positions[i] - centroid) / (env.GX + 1e-9)
        if env.wind_enabled:
            w_raw = env.wind_field.at(env.positions[i])
            wind_n = w_raw / 0.6
        else:
            wind_n = np.zeros(3)
        part = np.concatenate([pos_n, vel_n, bat_n, cov_n, rel_c, wind_n])
        parts.append(part)
    obs = np.concatenate(parts).astype(np.float32).reshape(1, -1)
    return obs


def _try_load_fa_waypoints(n_drones):
    if os.path.exists(FA_WP_PATH):
        wp = np.load(FA_WP_PATH)
        if wp.shape[0] == n_drones:
            print(f"[INFO] Loaded FA waypoints from {FA_WP_PATH}")
            return wp
    return None


def _waypoint_action(positions, waypoints, wp_idx, max_speed=0.9, n_drones=6):
    action = np.zeros((n_drones, 3), dtype=float)
    for i in range(n_drones):
        idx = min(wp_idx[i], waypoints.shape[1] - 1)
        target = waypoints[i, idx]
        diff = target - positions[i]
        dist = np.linalg.norm(diff) + 1e-9
        vel = (diff / dist) * min(dist, max_speed)
        action[i] = np.clip(vel, -1.0, 1.0)
    return action.flatten()


def _grid_waypoints(n_drones, GX, GY, cruise_z, n_waypoints):
    waypoints = np.zeros((n_drones, n_waypoints, 3))
    strip_w = GX / n_drones
    for i in range(n_drones):
        x_center = strip_w * i + strip_w / 2
        for k in range(n_waypoints):
            frac = k / max(n_waypoints - 1, 1)
            y = frac * (GY - 4) + 2
            x = x_center + ((-1) ** k) * strip_w * 0.3
            waypoints[i, k] = [np.clip(x, 1, GX - 1), y, cruise_z]
    return waypoints


# ==========================================================================
def run_and_capture(max_steps=2000, fa_iterations=40, ra_iterations=25,
                     use_ppo=True, blend_alpha=0.35):
    env = MultiDroneCoverageEnv(
        n_drones=6, wind_enabled=True, thermal_enabled=True, sensor_noise_std=0.04,
    )
    obs, _ = env.reset()
    n_drones = env.n_drones

    waypoints = _try_load_fa_waypoints(n_drones)
    if waypoints is None:
        print(f"[FA] Running Firefly Algorithm ({fa_iterations} iters)...")
        try:
            from fa_coverage import FireflyPlanner
            fa = FireflyPlanner(n_drones=n_drones, n_waypoints=N_WAYPOINTS_FA,
                                 n_fireflies=25, max_iter=fa_iterations)
            fa.optimize(verbose=True)
            waypoints = fa.get_best_waypoints()
            stats = fa.get_coverage_stats()
            print(f"[FA] Done -- estimated coverage: {stats['coverage_ratio']*100:.1f}%")
        except Exception as e:
            print(f"[FA] Failed ({e}) -- using grid waypoints")
            waypoints = _grid_waypoints(n_drones, env.GX, env.GY, env.CRUISE_Z, N_WAYPOINTS_FA)

    try:
        from ra_coverage import RavenReplanner
        ra = RavenReplanner(n_drones=n_drones, max_iter=ra_iterations)
        ra_available = True
        print("[RA] Raven Replanner ready [OK]")
    except Exception as e:
        print(f"[RA] Not available ({e}) -- skipping adaptive replanning")
        ra = None
        ra_available = False

    model, vec_normalize = (None, None)
    if use_ppo:
        model, vec_normalize = _try_load_ppo()

    print(f"[HIERARCHICAL] blend_alpha={blend_alpha:.2f} "
          f"({'pure PPO' if blend_alpha == 0.0 else 'pure waypoint-following' if blend_alpha == 1.0 else 'PPO + FA/RA blend'})")

    wp_idx = np.zeros(n_drones, dtype=int)
    wp_advance_thresh = 3.5

    drone_paths = [[] for _ in range(n_drones)]
    frames_data = []
    coverage_hist, collision_hist, battery_hist, path_hist, wind_hist = [], [], [], [], []

    print(f"\n[RUN] Starting integrated mission -- {max_steps} steps, {n_drones} drones")
    print("=" * 60)

    for step in range(max_steps):
        if ra_available and step > 0 and step % REPLAN_INTERVAL == 0:
            print(f"  [RA] Replanning at step {step} (coverage={env.coverage_ratio()*100:.1f}%)")
            try:
                new_wp = ra.replan(
                    current_positions=env.positions.copy(),
                    coverage_grid=env.coverage_grid.copy(),
                    n_remaining_waypoints=N_WAYPOINTS_RA,
                )
                waypoints = np.concatenate(
                    [waypoints[:, :wp_idx.min()], new_wp], axis=1
                )[:, :N_WAYPOINTS_FA]
                wp_idx = np.clip(wp_idx, 0, waypoints.shape[1] - 1)
            except Exception as e:
                print(f"  [RA] Replan failed: {e}")

        wp_action = _waypoint_action(
            env.positions, waypoints, wp_idx, max_speed=env.max_speed, n_drones=n_drones
        )

        if model is not None:
            ppo_obs = _build_real_obs(env)
            if vec_normalize is not None:
                ppo_obs = vec_normalize.normalize_obs(ppo_obs)
            action_raw, _ = model.predict(ppo_obs, deterministic=True)
            ppo_action = action_raw.flatten() if hasattr(action_raw, 'flatten') else action_raw
            action = np.clip((1.0 - blend_alpha) * ppo_action + blend_alpha * wp_action, -1.0, 1.0)
        else:
            action = wp_action

        obs, reward, terminated, truncated, info = env.step(action)

        for i in range(n_drones):
            idx = min(wp_idx[i], waypoints.shape[1] - 1)
            if np.linalg.norm(env.positions[i] - waypoints[i, idx]) < wp_advance_thresh:
                wp_idx[i] = min(wp_idx[i] + 1, waypoints.shape[1] - 1)

        for i in range(n_drones):
            drone_paths[i].append(env.positions[i].copy())

        coverage_hist.append(info["coverage_pct"])
        collision_hist.append(info["total_collisions"])
        battery_hist.append(info["total_battery_used"])
        path_hist.append(info["total_path_length"])
        wind_hist.append(info["wind_speed"])

        frames_data.append({
            "step": step, "positions": env.positions.copy(), "coverage": env.coverage_grid.copy(),
            "batteries": np.array(info["batteries"]), "phases": list(info["phases"]),
            "motor_health": np.array(info["motor_health"]),
            "dyn_pos": [p.copy() for p in env.dyn.positions] if env.dyn.positions else [],
            "coverage_pct": info["coverage_pct"], "collisions": info["total_collisions"],
            "battery_used": info["total_battery_used"], "path_length": info["total_path_length"],
            "wind_speed": info["wind_speed"], "drone_paths": [list(drone_paths[i]) for i in range(n_drones)],
            "waypoints": waypoints.copy(), "wp_idx": wp_idx.copy(),
        })

        if step % 100 == 0:
            print(f"  step={step:4d} | coverage={info['coverage_pct']:5.1f}% "
                  f"| collisions={info['total_collisions']:3d} "
                  f"| battery_used={info['total_battery_used']:6.1f} "
                  f"| wind={info['wind_speed']:.3f}")

        if terminated or truncated:
            print(f"\n[RUN] Episode ended at step {step}: coverage={info['coverage_pct']:.1f}%")
            break

    print("\n[FINAL STATS]")
    last = frames_data[-1]
    print(f"  blend_alpha       : {blend_alpha:.2f}")
    print(f"  Coverage          : {last['coverage_pct']:.2f}%")
    print(f"  Total collisions  : {last['collisions']}")
    print(f"  Total battery used: {last['battery_used']:.1f}")
    print(f"  Total path length : {last['path_length']:.1f}")

    return env, frames_data, coverage_hist, collision_hist, battery_hist, path_hist


# ==========================================================================
def save_video(env, frames_data, coverage_hist, collision_hist, battery_hist, path_hist,
                video_path=DEFAULT_VIDEO_OUT, fps=12, frame_skip=3):
    n_drones = env.n_drones
    GX, GY = env.GX, env.GY
    render_frames = frames_data[::frame_skip]
    total_frames = len(render_frames)
    print(f"[VIDEO] Rendering {total_frames} frames -> {video_path}")

    fig = plt.figure(figsize=(18, 11), facecolor="#0d0d1a")
    fig.suptitle("Multi-Drone Coverage  |  Hierarchical PPO + FA + RA",
                 color="white", fontsize=14, fontweight="bold", y=0.98)
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32, left=0.06, right=0.97, top=0.93, bottom=0.06)
    ax_map, ax_met, ax_bat, ax_stat = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
                                        fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
    for ax in [ax_map, ax_met, ax_bat, ax_stat]:
        ax.set_facecolor("#131328")
        for spine in ax.spines.values():
            spine.set_color("#3a3a6a")
        ax.tick_params(colors="white")

    from multi_drone_coverage_env import RECHARGE_STATIONS_XY
    rs_xy = np.array(RECHARGE_STATIONS_XY, dtype=float)

    def animate(frame_idx):
        fd = render_frames[frame_idx]
        ax_map.clear(); ax_map.set_facecolor("#131328")
        cov_img = fd["coverage"].astype(float)
        ax_map.imshow(cov_img.T, origin="lower", cmap="YlGn", vmin=0, vmax=1, alpha=0.85,
                      extent=[0, GX, 0, GY], aspect="auto")
        ax_map.scatter(rs_xy[:, 0], rs_xy[:, 1], s=120, marker="s", c="magenta",
                       edgecolors="white", linewidths=0.8, zorder=5)
        if fd["dyn_pos"]:
            dp = np.array(fd["dyn_pos"])
            ax_map.scatter(dp[:, 0], dp[:, 1], s=55, c="royalblue", alpha=0.7,
                           edgecolors="white", linewidths=0.5, zorder=4)
        for i in range(n_drones):
            col = DRONE_COLORS[i]
            path = fd["drone_paths"][i]
            if len(path) > 1:
                pts = np.array(path)
                ax_map.plot(pts[:, 0], pts[:, 1], color=col, linewidth=1.0, alpha=0.55, zorder=3)
            pos = fd["positions"][i]
            ax_map.scatter(pos[0], pos[1], s=90, c=col, edgecolors="white", linewidths=0.8, zorder=6, marker="^")
            wp_i = fd["wp_idx"][i]
            wp_pt = fd["waypoints"][i, min(wp_i, fd["waypoints"].shape[1] - 1)]
            ax_map.scatter(wp_pt[0], wp_pt[1], s=40, marker="x", c=col, linewidths=1.2, alpha=0.7, zorder=5)
        ax_map.set_xlim(0, GX); ax_map.set_ylim(0, GY)
        ax_map.set_title(f"Step {fd['step']:4d} | Coverage: {fd['coverage_pct']:.1f}%", fontsize=9)

        ax_met.clear(); ax_met.set_facecolor("#131328")
        t_end = fd["step"] + 1
        xs = range(min(t_end, len(coverage_hist)))
        ax_met.plot(list(xs), coverage_hist[:t_end], color="#00ff88", linewidth=1.4)
        ax_met.set_ylim(0, 105); ax_met.set_title("Coverage %", fontsize=9)

        ax_bat.clear(); ax_bat.set_facecolor("#131328")
        bats = fd["batteries"]
        for i in range(n_drones):
            pct = bats[i] / env.battery_capacity * 100
            bar_color = "#00ff88" if pct > 50 else "#ffaa00" if pct > 20 else "#ff4455"
            ax_bat.barh(i, pct, color=bar_color, alpha=0.85, height=0.6)
        ax_bat.set_xlim(0, 110); ax_bat.set_title("Per-Drone Battery", fontsize=9)

        ax_stat.clear(); ax_stat.axis("off")
        ax_stat.set_title(f"Collisions={fd['collisions']} | Path={fd['path_length']:.0f} | Bat={fd['battery_used']:.0f}", fontsize=9)

    anim = FuncAnimation(fig, animate, frames=total_frames, interval=1000 // fps, blit=False)
    saved_path = video_path
    try:
        writer = FFMpegWriter(fps=fps, bitrate=1800)
        anim.save(video_path, writer=writer, dpi=110)
        print(f"[VIDEO] [OK] Saved MP4 -> {os.path.abspath(video_path)}")
    except Exception as e:
        print(f"[VIDEO] ffmpeg not available ({e}). Saving as GIF...")
        gif_path = video_path.replace(".mp4", ".gif")
        saved_path = gif_path
        writer = PillowWriter(fps=fps)
        anim.save(gif_path, writer=writer, dpi=85)
        print(f"[VIDEO] [OK] Saved GIF -> {os.path.abspath(gif_path)}")
    plt.close(fig)
    return saved_path


def main():
    parser = argparse.ArgumentParser(description="Hierarchical PPO+FA+RA visualiser")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--fa-iter", type=int, default=40)
    parser.add_argument("--ra-iter", type=int, default=25)
    parser.add_argument("--no-ppo", action="store_true")
    parser.add_argument("--blend-alpha", type=float, default=0.35,
                        help="0.0=pure PPO, 1.0=pure waypoint-following, default 0.35")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--skip", type=int, default=3)
    parser.add_argument("--output", type=str, default=DEFAULT_VIDEO_OUT)
    args = parser.parse_args()

    env, frames_data, cov_h, col_h, bat_h, path_h = run_and_capture(
        max_steps=args.steps, fa_iterations=args.fa_iter, ra_iterations=args.ra_iter,
        use_ppo=(not args.no_ppo), blend_alpha=args.blend_alpha,
    )

    if not args.no_video and frames_data:
        saved = save_video(env, frames_data, cov_h, col_h, bat_h, path_h,
                           video_path=args.output, fps=args.fps, frame_skip=args.skip)
        print(f"\n[DONE] Video saved to: {os.path.abspath(saved)}")
    else:
        print("\n[DONE] No video saved.")


if __name__ == "__main__":
    main()
