#!/usr/bin/env python3
"""
ppo_inference_node.py
======================
Tier 3 (real-time flight controller) of the 3-tier architecture. Loads the
trained PPO policy (models/best_model_multi/best_model.zip, falling back to
models/ppo_multi_drone_final.zip) plus its VecNormalize statistics
(models/multi_drone_vecnorm.pkl), assembles the same 14-value-per-drone
observation the policy was trained on from LIVE ROS2 topics, runs the policy
forward each control step, and publishes /model/droneN/cmd_vel.

Requires the policy .zip and multi_drone_vecnorm.pkl to be importable --
keep this file in ~/drone_coverage_ros/nodes/, same pattern as Stages 5/6.

-----------------------------------------------------------------------
KNOWN PLACEHOLDERS -- read before demoing
-----------------------------------------------------------------------
1. BATTERY: obs requires battery_norm (1 value). Stage 8 (battery telemetry)
   is not built yet, so there is no live battery signal. This node feeds a
   constant 1.0 (full battery) for every drone. This means the policy will
   never see a low-battery state and won't trigger recharge-seeking
   behaviour from real telemetry -- only from whatever it learned to do at
   full battery in training. Wire in real values here once Stage 8 exists.

2. WIND: obs requires wind_norm (3 values, x/y/z at the drone's position).
   There is no real wind sensor. This node feeds [0, 0, 0], same fallback
   the original Stage 7 spec called out as an acceptable option.

3. SAFETY BUBBLE: the training environment computed proximity to obstacles
   using EXACT oracle positions (it has direct access to the obstacle
   arrays -- real drones don't get that). This node instead drives the
   safety override off each drone's live LiDAR scan: if the closest LiDAR
   return is under SAFETY_OVERRIDE_TRIGGER (1.17 m, matching the spec's
   0.65 x safety_radius=1.8m from the training env), the policy's action
   for that drone is replaced with a repulsion vector pointing away from
   the closest scan ray, scaled to max_speed. This is a reasonable and
   arguably more realistic implementation than trying to replicate the
   simulation's oracle-position method, which has no real-sensor analogue.
-----------------------------------------------------------------------
"""

import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Pose, Twist
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

N_DRONES = 6
GRID_X = 100
GRID_Y = 100
CRUISE_Z = 6.0
MAX_SPEED = 1.8              # must match MultiDroneCoverageEnv's max_speed
SAFETY_RADIUS = 1.8          # must match MultiDroneCoverageEnv's safety_radius
SAFETY_OVERRIDE_TRIGGER = SAFETY_RADIUS * 0.65   # 1.17 m, per spec
CONTROL_HZ = 10.0            # policy inference rate

MODEL_DIR = os.path.join(os.path.expanduser("~"), "Drone_Navigation-main", "models")
_CANDIDATE_MODEL_PATHS = [
    os.path.join(MODEL_DIR, "best_model_multi", "best_model.zip"),
    os.path.join(MODEL_DIR, "ppo_multi_drone_final.zip"),
]
VECNORM_PATH = os.path.join(MODEL_DIR, "multi_drone_vecnorm.pkl")


def _find_model_path():
    for p in _CANDIDATE_MODEL_PATHS:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "No trained multi-drone PPO model found. Checked:\n  "
        + "\n  ".join(_CANDIDATE_MODEL_PATHS)
        + "\nHas training finished? Check ~/Drone_Navigation-main/training_log.txt"
    )


class PPOInferenceNode(Node):
    def __init__(self):
        super().__init__('ppo_inference_node')

        # -- Load policy + normalization stats ------------------------------
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

        model_path = _find_model_path()
        self.get_logger().info(f"Loading PPO policy from: {model_path}")
        self.model = PPO.load(model_path, device='cpu')

        self.vec_normalize = None
        if os.path.isfile(VECNORM_PATH):
            self.get_logger().info(f"Loading VecNormalize stats from: {VECNORM_PATH}")
            # Build a throwaway env purely to satisfy VecNormalize.load's
            # wrapper requirements -- we never step it, only use it to hold
            # the running mean/var statistics for normalize_obs().
            sys.path.insert(0, os.path.join(
                os.path.expanduser("~"), "Drone_Navigation-main", "src"))
            from multi_drone_coverage_env import MultiDroneCoverageEnv
            dummy_env = DummyVecEnv([lambda: MultiDroneCoverageEnv(n_drones=N_DRONES)])
            self.vec_normalize = VecNormalize.load(VECNORM_PATH, dummy_env)
            self.vec_normalize.training = False
            self.vec_normalize.norm_reward = False
        else:
            self.get_logger().warning(
                "No VecNormalize stats found -- running on RAW (unnormalized) "
                "observations. The policy was trained on normalized inputs, "
                "so this will likely produce poor/erratic behaviour. "
                "Training may not have finished saving yet."
            )

        # -- Live state ------------------------------------------------------
        self.positions = {i: None for i in range(1, N_DRONES + 1)}
        self.prev_positions = {i: None for i in range(1, N_DRONES + 1)}
        self.prev_pose_time = {i: None for i in range(1, N_DRONES + 1)}
        self.velocities = {i: np.zeros(3) for i in range(1, N_DRONES + 1)}
        self.min_lidar = {i: float('inf') for i in range(1, N_DRONES + 1)}
        self.lidar_repulsion = {i: np.zeros(3) for i in range(1, N_DRONES + 1)}
        self.latest_coverage_ratio = 0.0

        # Real-hardware tolerance for "reached cruise altitude" -- looser
        # than the sim's 1e-6 ASCENT_TOL since real pose data is noisier.
        # Per-drone flight phase, mirroring MultiDroneCoverageEnv's phase
        # state machine. The trained policy was only ever exercised (and
        # only ever needed to act) during "cruise" -- during "ascend" the
        # ENV itself overrides the action with a forced straight-up climb,
        # ignoring whatever the policy outputs. Without replicating that
        # here, drones never leave the ground: they sit at spawn, next to
        # obstacles, triggering constant safety overrides. This gate fixes
        # that by holding each drone in a scripted climb until it reaches
        # CRUISE_Z, then switching that drone over to the PPO policy.
        # 0.15m tolerance -- looser than the sim's 1e-6 ASCENT_TOL since
        # real pose data is noisier.
        self.ascend_tol = 0.15

        # -- Subscriptions -----------------------------------------------------
        for i in range(1, N_DRONES + 1):
            self.create_subscription(
                Pose, f'/drone{i}/pose', self._make_pose_cb(i), 10
            )
            self.create_subscription(
                LaserScan, f'/drone{i}/lidar/scan', self._make_lidar_cb(i), 10
            )

        self.create_subscription(Float32, '/coverage/ratio', self._ratio_cb, 10)

        # -- Publishers ----------------------------------------------------
        self.cmd_pubs = {
            i: self.create_publisher(Twist, f'/model/drone{i}/cmd_vel', 10)
            for i in range(1, N_DRONES + 1)
        }

        # -- Control loop ------------------------------------------------------
        self.timer = self.create_timer(1.0 / CONTROL_HZ, self._control_step)

        self.get_logger().info(
            f"PPO inference node online. Running policy at {CONTROL_HZ:.0f} Hz "
            f"once all 6 drone poses are available. "
            f"NOTE: battery and wind observations are placeholders -- see "
            f"module docstring."
        )

    # ------------------------------------------------------------------
    def _make_pose_cb(self, drone_id):
        def cb(msg: Pose):
            # Use the node's ROS clock (tied to Gazebo's /clock when
            # use_sim_time is true) instead of wall-clock time.time().
            # Under low real-time-factor, wall-clock and sim-time diverge
            # heavily -- dividing a real sim-time position delta by an
            # inflated wall-clock dt produces artificially tiny velocity
            # estimates, corrupting the policy's observation and plausibly
            # contributing to unstable/erratic actions.
            now = self.get_clock().now()
            new_pos = np.array([msg.position.x, msg.position.y, msg.position.z])

            prev_pos = self.positions[drone_id]
            prev_t = self.prev_pose_time[drone_id]
            if prev_pos is not None and prev_t is not None:
                dt_ns = (now - prev_t).nanoseconds
                dt = max(dt_ns / 1e9, 1e-3)
                self.velocities[drone_id] = (new_pos - prev_pos) / dt

            self.positions[drone_id] = new_pos
            self.prev_pose_time[drone_id] = now
        return cb

    def _make_lidar_cb(self, drone_id):
        def cb(msg: LaserScan):
            ranges = np.array(msg.ranges, dtype=float)
            ranges = ranges[np.isfinite(ranges)]
            if ranges.size == 0:
                self.min_lidar[drone_id] = float('inf')
                self.lidar_repulsion[drone_id] = np.zeros(3)
                return

            min_idx = int(np.argmin(ranges))
            min_range = float(ranges[min_idx])
            self.min_lidar[drone_id] = min_range

            if min_range < SAFETY_OVERRIDE_TRIGGER:
                # Direction of the closest obstacle ray, in the LiDAR's own
                # frame (assumed roughly aligned with drone body/world XY --
                # adjust angle_min/angle_increment offset here if your
                # lidar_2d frame is rotated relative to world frame).
                angle = msg.angle_min + min_idx * msg.angle_increment
                obstacle_dir = np.array([np.cos(angle), np.sin(angle), 0.0])
                # Repulsion points AWAY from the obstacle
                self.lidar_repulsion[drone_id] = -obstacle_dir
            else:
                self.lidar_repulsion[drone_id] = np.zeros(3)
        return cb

    def _ratio_cb(self, msg: Float32):
        self.latest_coverage_ratio = msg.data

    # ------------------------------------------------------------------
    def _build_observation(self):
        """Assemble the flattened 84-dim (14 x 6) observation, matching
        MultiDroneCoverageEnv._get_obs()'s per-drone layout exactly:
            pos_norm(3) + vel_norm(3) + battery_norm(1) + coverage_ratio(1)
            + rel_centroid_norm(3) + wind_norm(3)
        """
        positions = np.array([self.positions[i] for i in range(1, N_DRONES + 1)])
        centroid = positions.mean(axis=0)
        cov_ratio = self.latest_coverage_ratio

        parts = []
        for i in range(1, N_DRONES + 1):
            pos_n = self.positions[i] / np.array([GRID_X, GRID_Y, 15.0])
            vel_n = self.velocities[i] / MAX_SPEED
            bat_n = np.array([1.0])          # PLACEHOLDER -- see docstring
            cov_n = np.array([cov_ratio])
            rel_c = (self.positions[i] - centroid) / GRID_X
            wind_n = np.zeros(3)             # PLACEHOLDER -- see docstring

            part = np.concatenate([pos_n, vel_n, bat_n, cov_n, rel_c, wind_n])
            parts.append(part)

        return np.concatenate(parts).astype(np.float32).reshape(1, -1)  # (1, 84)

    # ------------------------------------------------------------------
    def _control_step(self):
        if any(self.positions[i] is None for i in range(1, N_DRONES + 1)):
            self.get_logger().warning(
                "Not all drone poses received yet -- skipping this control step.",
                throttle_duration_sec=5.0,
            )
            return

        # -- Ascend gate: any drone still below cruise altitude gets a
        # scripted straight-up climb command, bypassing the policy entirely
        # -- mirroring the training env's "ascend" phase override, where
        # the policy's action is ignored and a forced climb is substituted.
        # Without this, drones never leave the ground: the policy was never
        # trained to climb on its own, so it does nothing useful near the
        # ground and drones sit at spawn, next to obstacles, triggering
        # constant safety overrides.
        still_ascending = {
            i: (CRUISE_Z - self.positions[i][2]) > self.ascend_tol
            for i in range(1, N_DRONES + 1)
        }

        # Only run the (comparatively expensive) policy forward pass if at
        # least one drone actually needs it this step.
        action = None
        if not all(still_ascending.values()):
            obs = self._build_observation()
            if self.vec_normalize is not None:
                obs = self.vec_normalize.normalize_obs(obs)
            action_raw, _ = self.model.predict(obs, deterministic=True)
            action = np.clip(action_raw.flatten(), -1.0, 1.0).reshape(N_DRONES, 3)

        for idx in range(N_DRONES):
            drone_id = idx + 1

            if still_ascending[drone_id]:
                climb = min(MAX_SPEED, CRUISE_Z - self.positions[drone_id][2])
                climb = max(climb, 0.0)
                drone_action = np.array([0.0, 0.0, climb])
                self.get_logger().info(
                    f"Drone {drone_id}: ascending "
                    f"(z={self.positions[drone_id][2]:.2f}m -> {CRUISE_Z:.1f}m)",
                    throttle_duration_sec=3.0,
                )
            else:
                drone_action = action[idx] * MAX_SPEED

            # -- Safety override: LiDAR-triggered repulsion wins ----------
            # (applies only once cruising -- the ascend climb proceeds
            # regardless of nearby obstacles, same as the training env,
            # which does not obstacle-check the ascend phase either.)
            if not still_ascending[drone_id] and self.min_lidar[drone_id] < SAFETY_OVERRIDE_TRIGGER:
                drone_action = self.lidar_repulsion[drone_id] * MAX_SPEED
                self.get_logger().warning(
                    f"Drone {drone_id}: safety override "
                    f"(min_lidar={self.min_lidar[drone_id]:.2f}m < "
                    f"{SAFETY_OVERRIDE_TRIGGER:.2f}m)",
                    throttle_duration_sec=2.0,
                )

            twist = Twist()
            twist.linear.x = float(drone_action[0])
            twist.linear.y = float(drone_action[1])
            twist.linear.z = float(drone_action[2])
            self.cmd_pubs[drone_id].publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = PPOInferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
