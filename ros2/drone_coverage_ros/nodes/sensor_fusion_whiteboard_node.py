#!/usr/bin/env python3
"""
sensor_fusion_whiteboard_node.py
==================================
Per-project-spec sensor fusion layer:

    GLOBAL sensing  (environment awareness) <- LiDAR + Camera
    LOCAL  sensing  (proprioceptive state)  <- Ultrasonic + IMU (9-DOF:
                                                3 accel + 3 gyro + 3 mag)

Fuses each drone's raw sensor streams into two compact vectors and
publishes them to a shared "whiteboard" topic namespace, readable by any
other node (matching the project's existing whiteboard pattern used by
coverage_tracker_node.py for the coverage grid).

-----------------------------------------------------------------------
SCOPING NOTE -- read before extending
-----------------------------------------------------------------------
No custom .msg package is used here (that requires a new ROS2 package
and a colcon build, which was judged too much time risk this close to
a demo). Instead, fused output uses std_msgs/Float32MultiArray with a
FIXED, DOCUMENTED field layout (see GLOBAL_LAYOUT / LOCAL_LAYOUT below).
If this whiteboard graduates past the demo, promoting these to a real
custom message type (e.g. WhiteboardState.msg) is the natural next step
-- array-index-based access is fine for a prototype, brittle long-term.

GLOBAL sensing vector (11 floats) -- from LiDAR + Camera:
    [0:8]  8-sector minimum LiDAR range (coarse "which direction is an
           obstacle in" -- 360 deg split into 8 x 45 deg sectors)
    [8:11] mean camera RGB (very lightweight visual summary -- NOT
           object detection or real perception; a genuine CV pipeline
           was out of scope for the remaining time budget)

LOCAL sensing vector (10 floats) -- from Ultrasonic + IMU(9-DOF):
    [0]    min ultrasonic range (forward proximity)
    [1:4]  linear acceleration (x, y, z)      -- 3 DOF
    [4:7]  angular velocity (x, y, z)         -- 3 DOF
    [7:10] magnetic field (x, y, z)           -- 3 DOF
    (linear accel + angular velocity + magnetic field = 9-DOF IMU, per spec)

Published per drone N to:
    /whiteboard/droneN/global_sensing   (Float32MultiArray, 11 values)
    /whiteboard/droneN/local_sensing    (Float32MultiArray, 10 values)
    /whiteboard/droneN/fused_state      (Float32MultiArray, 21 values --
                                          global + local concatenated,
                                          for consumers that want everything
                                          from one topic)
"""

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, Image, Imu, MagneticField
from std_msgs.msg import Float32MultiArray

N_DRONES = 6
N_LIDAR_SECTORS = 8
PUBLISH_HZ = 5.0   # throttled below raw sensor rates (10-50 Hz); a
                   # summary/whiteboard doesn't need to update as fast
                   # as the raw streams feeding it.

GLOBAL_LEN = N_LIDAR_SECTORS + 3   # 8 lidar sectors + 3 camera RGB mean
LOCAL_LEN = 1 + 3 + 3 + 3          # 1 ultrasonic + 3 accel + 3 gyro + 3 mag


class SensorFusionWhiteboardNode(Node):
    def __init__(self):
        super().__init__('sensor_fusion_whiteboard_node')

        # Latest raw readings per drone, per sensor. None until first
        # message arrives on that stream.
        self.lidar_sectors = {i: None for i in range(1, N_DRONES + 1)}
        self.camera_rgb_mean = {i: None for i in range(1, N_DRONES + 1)}
        self.ultrasonic_min = {i: None for i in range(1, N_DRONES + 1)}
        self.imu_accel = {i: None for i in range(1, N_DRONES + 1)}
        self.imu_gyro = {i: None for i in range(1, N_DRONES + 1)}
        self.imu_mag = {i: None for i in range(1, N_DRONES + 1)}

        self.global_pubs = {}
        self.local_pubs = {}
        self.fused_pubs = {}

        for i in range(1, N_DRONES + 1):
            self.create_subscription(
                LaserScan, f'/drone{i}/lidar/scan', self._make_lidar_cb(i), 10
            )
            self.create_subscription(
                Image, f'/drone{i}/camera/image_raw', self._make_camera_cb(i), 10
            )
            self.create_subscription(
                LaserScan, f'/drone{i}/ultrasonic/range', self._make_ultrasonic_cb(i), 10
            )
            self.create_subscription(
                Imu, f'/drone{i}/imu/data', self._make_imu_cb(i), 10
            )
            self.create_subscription(
                MagneticField, f'/drone{i}/imu/mag', self._make_mag_cb(i), 10
            )

            self.global_pubs[i] = self.create_publisher(
                Float32MultiArray, f'/whiteboard/drone{i}/global_sensing', 10
            )
            self.local_pubs[i] = self.create_publisher(
                Float32MultiArray, f'/whiteboard/drone{i}/local_sensing', 10
            )
            self.fused_pubs[i] = self.create_publisher(
                Float32MultiArray, f'/whiteboard/drone{i}/fused_state', 10
            )

        self.timer = self.create_timer(1.0 / PUBLISH_HZ, self._publish_fused)

        self.get_logger().info(
            f"Sensor fusion whiteboard online. Publishing at {PUBLISH_HZ:.0f} Hz "
            f"per drone once each drone's 5 sensor streams have produced at "
            f"least one reading. GLOBAL <- LiDAR+Camera, LOCAL <- Ultrasonic+IMU(9-DOF)."
        )

    # ------------------------------------------------------------------
    def _make_lidar_cb(self, drone_id):
        def cb(msg: LaserScan):
            ranges = np.array(msg.ranges, dtype=float)
            n = len(ranges)
            if n == 0:
                return
            max_r = msg.range_max if msg.range_max > 0 else 100.0
            ranges = np.where(np.isfinite(ranges), ranges, max_r)

            # Split into N_LIDAR_SECTORS equal angular sectors, take the
            # min range in each -- coarse "nearest obstacle per direction".
            sector_edges = np.linspace(0, n, N_LIDAR_SECTORS + 1, dtype=int)
            sectors = np.full(N_LIDAR_SECTORS, max_r, dtype=float)
            for s in range(N_LIDAR_SECTORS):
                lo, hi = sector_edges[s], sector_edges[s + 1]
                if hi > lo:
                    sectors[s] = float(np.min(ranges[lo:hi]))
            self.lidar_sectors[drone_id] = sectors
        return cb

    def _make_camera_cb(self, drone_id):
        def cb(msg: Image):
            # Lightweight visual summary (mean RGB) -- NOT object
            # detection. A real perception pipeline (feature extraction,
            # detection model, etc.) was out of scope for the remaining
            # time; this is a genuine but intentionally minimal fusion
            # input, documented as such.
            try:
                channels = 3 if msg.encoding in ('rgb8', 'bgr8') else None
                if channels is None or msg.height == 0 or msg.width == 0:
                    return
                arr = np.frombuffer(msg.data, dtype=np.uint8)
                expected = msg.height * msg.width * channels
                if arr.size < expected:
                    return
                arr = arr[:expected].reshape(msg.height, msg.width, channels)
                mean_rgb = arr.reshape(-1, channels).mean(axis=0)
                if msg.encoding == 'bgr8':
                    mean_rgb = mean_rgb[::-1]  # normalize to RGB order
                self.camera_rgb_mean[drone_id] = mean_rgb.astype(float)
            except Exception as e:
                self.get_logger().warning(
                    f"Drone {drone_id}: camera decode failed ({e})",
                    throttle_duration_sec=10.0,
                )
        return cb

    def _make_ultrasonic_cb(self, drone_id):
        def cb(msg: LaserScan):
            ranges = np.array(msg.ranges, dtype=float)
            ranges = ranges[np.isfinite(ranges)]
            if ranges.size == 0:
                return
            self.ultrasonic_min[drone_id] = float(np.min(ranges))
        return cb

    def _make_imu_cb(self, drone_id):
        def cb(msg: Imu):
            self.imu_accel[drone_id] = np.array([
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.linear_acceleration.z,
            ])
            self.imu_gyro[drone_id] = np.array([
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z,
            ])
        return cb

    def _make_mag_cb(self, drone_id):
        def cb(msg: MagneticField):
            self.imu_mag[drone_id] = np.array([
                msg.magnetic_field.x,
                msg.magnetic_field.y,
                msg.magnetic_field.z,
            ])
        return cb

    # ------------------------------------------------------------------
    def _publish_fused(self):
        for i in range(1, N_DRONES + 1):
            has_global = (
                self.lidar_sectors[i] is not None
                and self.camera_rgb_mean[i] is not None
            )
            has_local = (
                self.ultrasonic_min[i] is not None
                and self.imu_accel[i] is not None
                and self.imu_gyro[i] is not None
                and self.imu_mag[i] is not None
            )

            if not (has_global and has_local):
                self.get_logger().info(
                    f"Drone {i}: waiting for all 5 sensor streams before "
                    f"first whiteboard publish (global={has_global}, local={has_local})",
                    throttle_duration_sec=5.0,
                )
                continue

            global_vec = np.concatenate([
                self.lidar_sectors[i], self.camera_rgb_mean[i]
            ]).astype(np.float32)
            local_vec = np.concatenate([
                [self.ultrasonic_min[i]],
                self.imu_accel[i], self.imu_gyro[i], self.imu_mag[i],
            ]).astype(np.float32)
            fused_vec = np.concatenate([global_vec, local_vec])

            g_msg = Float32MultiArray(); g_msg.data = global_vec.tolist()
            l_msg = Float32MultiArray(); l_msg.data = local_vec.tolist()
            f_msg = Float32MultiArray(); f_msg.data = fused_vec.tolist()

            self.global_pubs[i].publish(g_msg)
            self.local_pubs[i].publish(l_msg)
            self.fused_pubs[i].publish(f_msg)


def main(args=None):
    rclpy.init(args=args)
    node = SensorFusionWhiteboardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
