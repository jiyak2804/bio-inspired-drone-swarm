# src/sensor_drone_env.py
"""
SensorDroneCoverageEnv  --  Stage 8: on-board sensors as PPO inputs
====================================================================

Extends MultiDroneCoverageEnv (which is NOT modified) so that the PPO
policy actually SEES the drone's own sensors, using the same sensor layout
as the Gazebo drones and the ROS2 sensor-fusion whiteboard:

  Per drone, appended to the original 14 values (-> 26 per drone, 156 total):
    lidar_sectors(8)   360-degree LiDAR, min range per 45-degree sector,
                       0.15-12 m, sector order identical to the ROS2
                       whiteboard (sector 0 starts at -180 deg)   [/12]
    ultrasonic(1)      forward-facing (+x) cone +-0.17 rad, 0.02-4 m  [/4]
    accel(3)           IMU linear acceleration, gravity removed   [/max_speed]

  Not used as policy inputs (on purpose):
    camera, gyroscope, magnetometer -- this NumPy simulator has no images
    and no attitude (rotation) dynamics, so these readings could not be
    simulated faithfully. They remain on the ROS2 whiteboard for monitoring.

Other differences from the original env (all switchable, see __init__):
  * safety_mode="lidar": the emergency avoidance override is triggered by
    the simulated LiDAR (min range < 0.65 x 1.8 m = 1.17 m) instead of
    perfect obstacle knowledge -- exactly what the ROS2 node can do.
  * prox_weight: small penalty for flying close to anything the LiDAR
    sees, so the policy has a reason to use its sensors.
  * Separate counters: obstacle hits vs. drone-drone separation breaches
    vs. safety-override activations (the original lumps the first two
    together into "total_collisions", which is kept unchanged).
  * Random training maps are generated in memory only -- the shared
    dataset/static_obstacles.npy (used by the visualizers and Gazebo
    world) is never overwritten.

With sensor_obs=False, safety_mode="oracle", prox_weight=0 the dynamics
are identical to MultiDroneCoverageEnv (verified by test_sensor_env.py),
so the same class can evaluate the original 84-input policy with the
extra counters.
"""

import math
from unittest import mock

import numpy as np
from gymnasium import spaces

import generate_static_obstacles as _gso
from multi_drone_coverage_env import MultiDroneCoverageEnv

# -- Sensor constants (match drone_coverage_ros/models/droneN_*.sdf) ----------
LIDAR_SECTORS   = 8
LIDAR_MAX       = 12.0
LIDAR_MIN       = 0.15
US_HALF_ANGLE   = 0.17
US_MAX          = 4.0
US_MIN          = 0.02
DYN_RADIUS      = 0.5      # dynamic obstacle body radius (m)
DRONE_RADIUS    = 0.3      # other drones seen by LiDAR (m)
Z_BAND          = 1.0      # vertical band the 2-D LiDAR plane can hit
SENSOR_DIMS     = LIDAR_SECTORS + 1 + 3
BASE_DIMS       = 14


def generate_static_in_memory():
    """Same random map generator as before, but nothing is written to disk."""
    with mock.patch.object(_gso.np, "save", lambda *a, **k: None), \
         mock.patch("builtins.print", lambda *a, **k: None):
        return _gso.generate_static_obstacles()


class SensorDroneCoverageEnv(MultiDroneCoverageEnv):

    def __init__(self, sensor_obs=True, safety_mode="lidar", prox_weight=0.3,
                 prox_dist=2.0, lidar_noise_std=0.03, imu_noise_std=0.02,
                 quiet=True, **kwargs):
        super().__init__(**kwargs)
        assert safety_mode in ("lidar", "oracle")
        self.sensor_obs      = bool(sensor_obs)
        self.safety_mode     = safety_mode
        self.prox_weight     = float(prox_weight)
        self.prox_dist       = float(prox_dist)
        self.lidar_noise_std = float(lidar_noise_std)
        self.imu_noise_std   = float(imu_noise_std)
        self.quiet           = quiet

        per_drone = BASE_DIMS + (SENSOR_DIMS if self.sensor_obs else 0)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(per_drone * self.n_drones,), dtype=np.float32
        )
        self._cache_static()
        self.lidar    = None   # (N, 8)  metres
        self.ultra    = None   # (N,)    metres
        self.accel    = None   # (N, 3)
        self.lidar_dir_min = None  # (N, 2) unit vector toward closest LiDAR return

    # ------------------------------------------------------------------ helpers
    def _cache_static(self):
        """Obstacle voxel centres, cached once per map (the original env
        recomputes np.argwhere over the full 3-D grid on every call)."""
        self._static_centers = np.argwhere(self.static).astype(float) + 0.5
        self._slice_xy = []
        for z in range(self.GZ):
            idx = np.argwhere(self.static[:, :, z])
            self._slice_xy.append(idx.astype(float) + 0.5)

    def _min_dist_obstacles(self, pos):
        min_d = float("inf")
        if self._static_centers.size > 0:
            d = np.linalg.norm(self._static_centers - pos.reshape(1, 3), axis=1)
            min_d = min(min_d, float(np.min(d)))
        if self.dyn.positions:
            d = np.linalg.norm(np.array(self.dyn.positions) - pos.reshape(1, 3), axis=1)
            min_d = min(min_d, float(np.min(d)))
        return min_d

    def _repulsion_vector(self, pos):
        rep = np.zeros(3)
        if self._static_centers.size > 0:
            diffs = pos - self._static_centers
            dists = np.linalg.norm(diffs, axis=1)
            n = np.argmin(dists)
            rep += diffs[n] / (dists[n] + 1e-9) * 0.35
        if self.dyn.positions:
            dd = pos - np.array(self.dyn.positions)
            dn = np.linalg.norm(dd, axis=1)
            n = np.argmin(dn)
            rep += dd[n] / (dn[n] + 1e-9) * 0.35
        return rep

    # ------------------------------------------------------------------ sensors
    def _sense_one(self, i):
        """Simulated 2-D LiDAR (8 sectors) + forward ultrasonic for drone i.
        Returns (sectors[8], ultrasonic, unit vector to closest return)."""
        p = self.positions[i]
        zi = int(np.clip(p[2], 0, self.GZ - 1))

        # Gather candidate points: (x, y, body radius / half-size)
        pts, rad, box = [], [], []
        sl = self._slice_xy[zi]
        if sl.size:
            near = np.abs(sl - p[:2]).max(axis=1) < LIDAR_MAX + 1
            if near.any():
                pts.append(sl[near]); rad.append(np.zeros(near.sum())); box.append(np.ones(near.sum(), bool))
        if self.dyn.positions:
            dp = np.array(self.dyn.positions)
            m = np.abs(dp[:, 2] - p[2]) < Z_BAND
            if m.any():
                pts.append(dp[m, :2]); rad.append(np.full(m.sum(), DYN_RADIUS)); box.append(np.zeros(m.sum(), bool))
        others = np.delete(self.positions, i, axis=0)
        m = np.abs(others[:, 2] - p[2]) < Z_BAND * 0.5
        if m.any():
            pts.append(others[m, :2]); rad.append(np.full(m.sum(), DRONE_RADIUS)); box.append(np.zeros(m.sum(), bool))

        sectors = np.full(LIDAR_SECTORS, LIDAR_MAX)
        ultra = US_MAX
        closest_dir = np.zeros(2)
        if pts:
            P = np.concatenate(pts); R = np.concatenate(rad); B = np.concatenate(box)
            d = P - p[:2]
            # distance to surface: unit voxel (box) or sphere of radius R
            box_d = np.hypot(np.maximum(np.abs(d[:, 0]) - 0.5, 0), np.maximum(np.abs(d[:, 1]) - 0.5, 0))
            sph_d = np.maximum(np.hypot(d[:, 0], d[:, 1]) - R, 0)
            dist = np.where(B, box_d, sph_d)
            dist = np.clip(dist, LIDAR_MIN, None)
            ang = np.arctan2(d[:, 1], d[:, 0])
            inr = dist < LIDAR_MAX
            if inr.any():
                s = np.clip(((ang[inr] + math.pi) / (2 * math.pi / LIDAR_SECTORS)).astype(int), 0, LIDAR_SECTORS - 1)
                np.minimum.at(sectors, s, dist[inr])
                k = np.argmin(np.where(inr, dist, np.inf))
                closest_dir = d[k] / (np.linalg.norm(d[k]) + 1e-9)
            centre = np.hypot(d[:, 0], d[:, 1]) + 1e-9
            half_w = np.arctan2(np.where(B, 0.5, R), centre)
            cone = (np.abs(ang) <= US_HALF_ANGLE + half_w) & (dist < US_MAX)
            if cone.any():
                ultra = max(float(dist[cone].min()), US_MIN)
        if self.lidar_noise_std > 0:
            sectors = np.clip(sectors + np.random.normal(0, self.lidar_noise_std, LIDAR_SECTORS) * (sectors < LIDAR_MAX),
                              LIDAR_MIN, LIDAR_MAX)
        return sectors, ultra, closest_dir

    def _update_sensors(self, prev_vel):
        n = self.n_drones
        self.lidar = np.zeros((n, LIDAR_SECTORS)); self.ultra = np.zeros(n)
        self.lidar_dir_min = np.zeros((n, 2))
        for i in range(n):
            self.lidar[i], self.ultra[i], self.lidar_dir_min[i] = self._sense_one(i)
        acc = self.velocities - prev_vel
        if self.imu_noise_std > 0:
            acc = acc + np.random.normal(0, self.imu_noise_std, acc.shape)
        self.accel = acc

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        if self.randomize_static:
            self.static = generate_static_in_memory()
            rs, self.randomize_static = self.randomize_static, False
            obs, info = super().reset(seed=seed, options=options)  # base reset w/o disk write
            self.randomize_static = rs
        else:
            obs, info = super().reset(seed=seed, options=options)
        self._cache_static()
        self.obstacle_hits = np.zeros(self.n_drones, dtype=int)
        self.separation_breaches = np.zeros(self.n_drones, dtype=int)
        self.override_count = np.zeros(self.n_drones, dtype=int)
        self.lidar = None
        if not (self.sensor_obs or self.safety_mode == "lidar"):
            return obs, info          # identical RNG stream to the original env
        self._update_sensors(self.velocities.copy())
        return self._get_obs(), info

    def step(self, action):
        """Copy of MultiDroneCoverageEnv.step with three marked changes:
        [S1] LiDAR-triggered safety override (safety_mode='lidar')
        [S2] separate obstacle / separation / override counters
        [S3] LiDAR proximity penalty (prox_weight)"""
        self.step_count += 1
        action = np.clip(np.array(action, dtype=float).reshape(self.n_drones, 3), -1.0, 1.0)
        prev_vel_all = self.velocities.copy()

        if self.wind_enabled:
            self.wind_field.step()
        if self.thermal_enabled:
            self.thermal_field.step()
        self.dyn.move(static=self.static, terrain=self.terrain)

        reward = -0.004 * self.n_drones
        step_path_total = step_battery_total = 0.0
        step_collision_total = 0
        trigger = self.safety_radius * 0.65

        for i in range(self.n_drones):
            if self.batteries[i] <= 0.0:
                continue
            prev_pos = self.positions[i].copy()
            phase = self.phases[i]
            mh = self.motor_health[i]

            if phase == "ascend":
                climb = max(min(self.max_speed * mh, self.CRUISE_Z - self.positions[i, 2]), 0.0)
                desired_vel = np.array([0.0, 0.0, climb])
            elif phase in ("cruise", "return_home"):
                dx, dy, dz = action[i] * self.max_speed * mh
                dx = np.clip(dx, -self.HORIZONTAL_STEP_CAP, self.HORIZONTAL_STEP_CAP)
                dy = np.clip(dy, -self.HORIZONTAL_STEP_CAP, self.HORIZONTAL_STEP_CAP)
                dz = np.clip(dz, -self.VERTICAL_CAP, self.VERTICAL_CAP)
                next_z = self.positions[i, 2] + dz
                if next_z < self.CRUISE_Z - self.VERTICAL_RANGE or next_z > self.CRUISE_Z + self.VERTICAL_RANGE:
                    dz = 0.0
                desired_vel = np.array([dx, dy, dz], dtype=float)
                if phase == "cruise" and (len(self.progress_wins[i]) >= self.stuck_window and
                        float(np.mean(self.progress_wins[i])) < self.stuck_thresh):
                    uncov = np.argwhere(~self.coverage_grid)
                    if uncov.size > 0:
                        t = uncov[np.random.randint(len(uncov))].astype(float) + 0.5
                        d = t - self.positions[i, :2]
                        d /= (np.linalg.norm(d) + 1e-9)
                        prop = self._clip_pos(self.positions[i] + np.array([d[0], d[1], 0.0]) * self.stuck_boost)
                        if self._min_dist_obstacles(prop) > 0.4:
                            self.positions[i] = prop
                            self.progress_wins[i].clear()
            elif phase == "recharge_descend":
                rs = self._nearest_recharge(self.positions[i])
                vec_xy = rs[:2] - self.positions[i, :2]
                dist_xy = np.linalg.norm(vec_xy) + 1e-9
                corr_xy = (vec_xy / dist_xy) * min(dist_xy, self.max_speed * mh)
                dz = np.clip(rs[2] - self.positions[i, 2], -self.max_speed, self.max_speed)
                desired_vel = np.array([corr_xy[0], corr_xy[1], dz], dtype=float)
            elif phase == "descend_land":
                sxy = self.starts_xy[i]
                diff_xy = np.array([sxy[0] + 0.5, sxy[1] + 0.5]) - self.positions[i, :2]
                dist_xy = np.linalg.norm(diff_xy) + 1e-9
                corr_xy = (diff_xy / dist_xy) * min(dist_xy, self.max_speed * mh)
                gz = float(self.terrain[int(np.clip(self.positions[i, 0], 0, self.GX - 1)),
                                        int(np.clip(self.positions[i, 1], 0, self.GY - 1))])
                dz = np.clip(gz + 0.5 - self.positions[i, 2], -0.15, 0.15)
                desired_vel = np.array([corr_xy[0], corr_xy[1], dz], dtype=float)
            else:
                desired_vel = np.zeros(3)

            wind_vec = self.wind_field.at(self.positions[i]) if self.wind_enabled else np.zeros(3)
            speed = np.linalg.norm(desired_vel) + 1e-9
            rho = self._air_density_factor(self.positions[i, 2])
            ge = self._ground_effect_factor(self.positions[i])
            drag = -self.drag_coeff * rho * ge * speed * desired_vel
            thermal_vec = np.array([0.0, 0.0, self.thermal_field.at(self.positions[i]) if self.thermal_enabled else 0.0])
            wake = self._compute_wake_turbulence(i)
            effective_vel = desired_vel + wind_vec + drag + thermal_vec + wake
            effective_vel = self.smooth_alpha * effective_vel + (1.0 - self.smooth_alpha) * self.velocities[i]

            # [S1] safety override
            if self.safety_mode == "oracle":
                tentative = self._clip_pos(self.positions[i] + effective_vel)
                if self._min_dist_obstacles(tentative) < trigger:
                    effective_vel = np.clip(self._repulsion_vector(self.positions[i]), -self.max_speed, self.max_speed)
                    self.override_count[i] += 1
            elif phase != "ascend" and self.lidar is not None and self.lidar[i].min() < trigger:
                away = -self.lidar_dir_min[i]
                effective_vel = np.array([away[0], away[1], 0.0]) * 0.70
                self.override_count[i] += 1

            self.velocities[i] = effective_vel
            new_pos = self._clip_pos(self.positions[i] + effective_vel)

            collided = False
            if self._min_dist_obstacles(new_pos) < 0.40:
                reward -= self.w_collision
                new_pos = self.positions[i].copy()
                collided = True
                self.total_collisions[i] += 1
                self.obstacle_hits[i] += 1          # [S2]
                step_collision_total += 1

            in_home_zone = np.linalg.norm(new_pos[:2] - np.array([5.0, 5.0])) < 12.0
            is_returning = phase in ["return_home", "descend_land", "landed"]
            if not in_home_zone and not is_returning:
                for j in range(self.n_drones):
                    if j != i and self.phases[j] not in ["return_home", "descend_land", "landed"]:
                        if np.linalg.norm(new_pos - self.positions[j]) < self.safety_radius:
                            reward -= 4.0
                            if not collided:
                                self.total_collisions[i] += 1
                                self.separation_breaches[i] += 1   # [S2]
                                step_collision_total += 1

            ground_z = None
            if phase == "descend_land":
                ground_z = float(self.terrain[int(np.clip(self.positions[i, 0], 0, self.GX - 1)),
                                              int(np.clip(self.positions[i, 1], 0, self.GY - 1))])
                if abs(self.positions[i, 2] - (ground_z + 0.5)) < 0.2:
                    self.positions[i, 2] = ground_z + 0.5
                    self.velocities[i] = np.zeros(3)
                    new_pos = self.positions[i].copy()
            self.positions[i] = new_pos

            landed = phase == "descend_land" and abs(self.positions[i, 2] - (ground_z + 0.5)) < 0.2
            step_dist = 0.0 if landed else float(np.linalg.norm(new_pos - prev_pos))
            self.total_path_length[i] += step_dist
            step_path_total += step_dist
            reward -= self.w_path * step_dist

            drain = self.battery_drain_base + 0.5 * np.linalg.norm(wind_vec) + 0.002 * np.linalg.norm(effective_vel) ** 2
            if landed:
                drain = 0.0
            self.batteries[i] = max(0.0, self.batteries[i] - drain)
            self.total_battery_used[i] += drain
            step_battery_total += drain
            reward -= self.w_battery * drain

            if np.random.random() < self.motor_fail_prob:
                self.motor_health[i] = max(0.5, self.motor_health[i] - np.random.uniform(0.02, 0.08))
            self.progress_wins[i].append(np.linalg.norm(new_pos - prev_pos))

            if phase == "ascend":
                if self.positions[i, 2] >= self.CRUISE_Z - self.ASCENT_TOL:
                    self.positions[i, 2] = self.CRUISE_Z
                    self.velocities[i, 2] = 0.0
                    self.phases[i] = "cruise"
            elif phase in ("cruise", "return_home"):
                if self.batteries[i] < 30.0:
                    self.pre_recharge_phase[i] = phase
                    self.phases[i] = "recharge_descend"
            elif phase == "recharge_descend":
                rs = self._nearest_recharge(self.positions[i])
                if np.linalg.norm(self.positions[i, :2] - rs[:2]) < 0.5 and abs(self.positions[i, 2] - rs[2]) < 0.5:
                    self.batteries[i] = self.battery_capacity
                    self.positions[i] = np.array([rs[0], rs[1], self.CRUISE_Z])
                    self.velocities[i, :] = 0.0
                    self.phases[i] = self.pre_recharge_phase[i]
                    if not self.quiet:
                        print(f"[INFO] Drone {i} recharged. Resuming phase: {self.phases[i]}")
            # (original's return_home -> descend_land branch is unreachable
            #  because of its elif ordering; kept unreachable here too)

        new_cells = self._update_coverage(self.positions[:, :2])
        reward += new_cells * 2.0
        if self.n_drones > 1:
            centroid = self.positions.mean(axis=0)
            reward += 0.02 * float(np.mean(np.linalg.norm(self.positions - centroid, axis=1)))

        # sensors are read AFTER the move, as a real drone would
        if self.sensor_obs or self.safety_mode == "lidar":
            self._update_sensors(prev_vel_all)
            if self.prox_weight > 0:                      # [S3]
                close = np.clip((self.prox_dist - self.lidar.min(axis=1)) / self.prox_dist, 0, 1)
                active = np.array([ph == "cruise" for ph in self.phases])
                reward -= self.prox_weight * float(np.sum(close * active))

        all_landed = True
        for i in range(self.n_drones):
            if self.batteries[i] <= 0.5:
                continue
            if self.phases[i] != "descend_land":
                all_landed = False; break
            gz = float(self.terrain[int(np.clip(self.positions[i, 0], 0, self.GX - 1)),
                                    int(np.clip(self.positions[i, 1], 0, self.GY - 1))])
            if abs(self.positions[i, 2] - (gz + 0.5)) > 0.25:
                all_landed = False; break

        coverage = self.coverage_ratio()
        truncated = self.step_count >= self.max_steps
        terminated = bool(coverage >= 0.995 or all_landed)
        wind_speed = float(np.linalg.norm(self.wind_field.at(np.array([50.0, 50.0, self.CRUISE_Z])))) if self.wind_enabled else 0.0

        info = {
            "coverage_ratio": coverage, "coverage_pct": coverage * 100.0, "new_cells": new_cells,
            "step": self.step_count,
            "total_collisions": int(self.total_collisions.sum()),
            "total_path_length": float(self.total_path_length.sum()),
            "total_battery_used": float(self.total_battery_used.sum()),
            "per_drone_collisions": self.total_collisions.tolist(),
            "per_drone_path": self.total_path_length.tolist(),
            "per_drone_battery": self.total_battery_used.tolist(),
            "step_collisions": step_collision_total, "step_path": step_path_total,
            "step_battery": step_battery_total,
            "phases": list(self.phases), "batteries": self.batteries.tolist(),
            "motor_health": self.motor_health.tolist(), "wind_speed": wind_speed,
            # [S2] new breakdown
            "obstacle_hits": int(self.obstacle_hits.sum()),
            "separation_breaches": int(self.separation_breaches.sum()),
            "safety_overrides": int(self.override_count.sum()),
        }
        if self.lidar is not None:
            info["lidar"] = self.lidar.copy()
            info["ultrasonic"] = self.ultra.copy()
        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ obs
    def sensor_features(self):
        """(N, 12) normalised sensor block, in the order the ROS2 node uses."""
        return np.concatenate([
            self.lidar / LIDAR_MAX,
            (self.ultra / US_MAX)[:, None],
            np.clip(self.accel / self.max_speed, -3, 3),
        ], axis=1)

    def _get_obs(self):
        base = super()._get_obs()
        if not self.sensor_obs:
            return base
        if self.lidar is None:
            sens = np.zeros((self.n_drones, SENSOR_DIMS))
        else:
            sens = self.sensor_features()
        base = base.reshape(self.n_drones, BASE_DIMS)
        return np.concatenate([base, sens], axis=1).ravel().astype(np.float32)
