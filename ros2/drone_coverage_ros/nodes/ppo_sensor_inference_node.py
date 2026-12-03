#!/usr/bin/env python3
"""
ppo_sensor_inference_node.py  --  Stage 8: the PPO controller reads the WHITEBOARD
==================================================================================
Same controller as ppo_inference_node.py (ascend gate, sim-time velocity,
LiDAR safety override, 10 Hz) but running the Stage 8 sensor-aware policy,
whose observation is 26 values per drone (156 total):

    14 original values (position, velocity, battery*, coverage, centroid, wind*)
  + 8  LiDAR sector minimums        <- /whiteboard/fused_state  global_sensing.lidar_sectors   (/12 m)
  + 1  ultrasonic range             <- /whiteboard/fused_state  local_sensing.ultrasonic_range (/4 m)
  + 3  linear acceleration          <- /whiteboard/fused_state  local_sensing.linear_acceleration
                                       (gravity removed, /max_speed, clipped to +-3)
  (* placeholders, unchanged from Stage 7 -- see ppo_inference_node.py)

So the sensor-fusion whiteboard is no longer only a monitoring topic: it is
the policy's sensor input. Camera, gyroscope and magnetometer stay on the
whiteboard but are not policy inputs (the training simulator cannot produce
them faithfully).

Training-consistency changes vs the Stage 7 node:
  * emergency LiDAR push = 0.7 m/s away from the closest return (training used
    0.7 per step), instead of the full 1.8 m/s.

Assumptions to state in a demo:
  * drone yaw stays ~0, so LiDAR sectors / IMU axes (body frame) line up with
    the world frame the policy was trained in (true for this velocity-
    controlled Gazebo setup);
  * the IMU sample is the latest raw reading (noisier than the simulated one).

Run (whiteboard node must be running too):
    source ~/drone_whiteboard_ws/install/setup.bash
    python3 ~/drone_coverage_ros/nodes/ppo_sensor_inference_node.py --ros-args -p use_sim_time:=true
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppo_inference_node as base  # noqa: E402  (Stage 7 node: reused, not modified)

from drone_whiteboard_msgs.msg import WhiteboardState  # noqa: E402

# Final system = last Stage 8 checkpoint (2.05 M steps), as in the 10-seed evaluation.
# Set S8_CHECKPOINT=best to load the best-by-training-eval checkpoint (1.4 M) instead.
_S8_ROOT = os.path.join(base.MODEL_DIR, "sensor_ppo")
if os.environ.get("S8_CHECKPOINT", "final").lower() == "best":
    S8_MODEL = os.path.join(_S8_ROOT, "best_model", "best_model.zip")
    S8_VECNORM = os.path.join(_S8_ROOT, "best_model", "vecnormalize.pkl")
else:
    S8_MODEL = os.path.join(_S8_ROOT, "sensor_ppo_final.zip")
    S8_VECNORM = os.path.join(_S8_ROOT, "sensor_ppo_vecnorm_final.pkl")

LIDAR_MAX, LIDAR_MIN = 12.0, 0.15
US_MAX, US_MIN = 4.0, 0.02
GRAVITY = 9.81
OVERRIDE_SPEED = 0.7          # matches SensorDroneCoverageEnv's LiDAR override


class SensorPPOInferenceNode(base.PPOInferenceNode):

    def __init__(self):
        super().__init__()      # Stage 7 setup: subscriptions, publishers, timer, ascend gate

        # -- swap in the Stage 8 policy + ITS OWN normalisation statistics --
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from sensor_drone_env import SensorDroneCoverageEnv
        for p in (S8_MODEL, S8_VECNORM):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Stage 8 file missing: {p} (has train_sensor_ppo.py saved a best model?)")
        self.get_logger().info(f"Stage 8: loading sensor-aware PPO from {S8_MODEL}")
        self.model = PPO.load(S8_MODEL, device="cpu")
        dummy = DummyVecEnv([lambda: SensorDroneCoverageEnv(n_drones=base.N_DRONES, sensor_obs=True)])
        self.vec_normalize = VecNormalize.load(S8_VECNORM, dummy)
        self.vec_normalize.training = False
        self.vec_normalize.norm_reward = False

        # -- whiteboard = sensor input --------------------------------------
        n = base.N_DRONES
        self.wb_lidar = {i: None for i in range(1, n + 1)}
        self.wb_ultra = {i: None for i in range(1, n + 1)}
        self.wb_accel = {i: None for i in range(1, n + 1)}
        self.create_subscription(WhiteboardState, "/whiteboard/fused_state", self._whiteboard_cb, 10)
        self.get_logger().info("Stage 8: policy observation = 14 state values + 12 whiteboard sensor values per drone")

    # ------------------------------------------------------------------
    def _whiteboard_cb(self, msg):
        d = int(msg.drone_id)
        if d not in self.wb_lidar:
            return
        self.wb_lidar[d] = np.clip(np.array(msg.global_sensing.lidar_sectors, dtype=float), LIDAR_MIN, LIDAR_MAX)
        self.wb_ultra[d] = float(np.clip(msg.local_sensing.ultrasonic_range, US_MIN, US_MAX))
        acc = np.array(msg.local_sensing.linear_acceleration, dtype=float)
        acc[2] -= GRAVITY                       # IMU reports +g on z while hovering
        self.wb_accel[d] = acc

    def sensor_block(self, drone_id):
        """12 normalised sensor values for one drone, same order/scaling as training."""
        lidar = self.wb_lidar[drone_id]
        if lidar is None:                       # nothing on the whiteboard yet -> "open space"
            self.get_logger().warning(f"Drone {drone_id}: no whiteboard data yet, using open-space defaults",
                                      throttle_duration_sec=5.0)
            return np.concatenate([np.ones(8), [1.0], np.zeros(3)])
        return np.concatenate([
            lidar / LIDAR_MAX,
            [self.wb_ultra[drone_id] / US_MAX],
            np.clip(self.wb_accel[drone_id] / base.MAX_SPEED, -3.0, 3.0),
        ])

    def _build_observation(self):
        state = super()._build_observation().reshape(base.N_DRONES, 14)
        sens = np.stack([self.sensor_block(i) for i in range(1, base.N_DRONES + 1)])
        return np.concatenate([state, sens], axis=1).astype(np.float32).reshape(1, -1)   # (1, 156)

    def _make_lidar_cb(self, drone_id):
        """Same closest-return override as Stage 7, scaled to the training push (0.7)."""
        stage7_cb = super()._make_lidar_cb(drone_id)

        def cb(msg):
            stage7_cb(msg)
            self.lidar_repulsion[drone_id] = self.lidar_repulsion[drone_id] * (OVERRIDE_SPEED / base.MAX_SPEED)
        return cb


def main(args=None):
    base.rclpy.init(args=args)
    node = SensorPPOInferenceNode()
    try:
        base.rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        base.rclpy.shutdown()


if __name__ == "__main__":
    main()
