#!/usr/bin/env python3
"""
sensor_fusion_whiteboard_node.py
==================================
Per-project-spec sensor fusion layer, COMMON WHITEBOARD version:

    GLOBAL sensing  (environment awareness) <- LiDAR + Camera
    LOCAL  sensing  (proprioceptive state)  <- Ultrasonic + IMU (9-DOF:
                                                3 accel + 3 gyro + 3 mag)

All 6 drones publish to the SAME shared topics (a true common whiteboard,
not one topic per drone) -- each message's drone_id field identifies the
source. Uses real custom message types (drone_whiteboard_msgs), generated
via rosidl in the sibling ament_cmake package, not an informal array
layout.

Published (shared across all drones):
    /whiteboard/global_sensing   (GlobalSensing)
    /whiteboard/local_sensing    (LocalSensing)
    /whiteboard/fused_state      (WhiteboardState -- global + local nested)
"""

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, Image, Imu, MagneticField
from std_msgs.msg import Header

from drone_whiteboard_msgs.msg import GlobalSensing, LocalSensing, WhiteboardState

N_DRONES = 6
N_LIDAR_SECTORS = 8
PUBLISH_HZ = 5.0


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

        # COMMON WHITEBOARD: one publisher per message type, shared by
        # all 6 drones -- not one publisher per drone.
        self.global_pub = self.create_publisher(GlobalSensing, '/whiteboard/global_sensing', 10)
        self.local_pub = self.create_publisher(LocalSensing, '/whiteboard/local_sensing', 10)
        self.fused_pub = self.create_publisher(WhiteboardState, '/whiteboard/fused_state', 10)

        self.timer = self.create_timer(1.0 / PUBLISH_HZ, self._publish_fused)

        self.get_logger().info(
            f"Sensor fusion whiteboard online (common-whiteboard mode). "
            f"Publishing at {PUBLISH_HZ:.0f} Hz per drone once each drone's "
            f"5 sensor streams have produced at least one reading. "
            f"GLOBAL <- LiDAR+Camera, LOCAL <- Ultrasonic+IMU(9-DOF)."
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
            try:
                channels = 3 if msg.encoding.lower() in ('rgb8', 'bgr8') else None
                if channels is None or msg.height == 0 or msg.width == 0:
                    self.get_logger().warning(
                        f"Drone {drone_id}: unexpected camera encoding "
                        f"'{msg.encoding}' -- skipping frame",
                        throttle_duration_sec=10.0,
                    )
                    return
                arr = np.frombuffer(msg.data, dtype=np.uint8)
                expected = msg.height * msg.width * channels
                if arr.size < expected:
                    return
                arr = arr[:expected].reshape(msg.height, msg.width, channels)
                mean_rgb = arr.reshape(-1, channels).mean(axis=0)
                if msg.encoding.lower() == 'bgr8':
                    mean_rgb = mean_rgb[::-1]
                self.camera_rgb_mean[drone_id] = mean_rgb.astype(float)
            except Exception as e:
                self.get_logger().warning(
                    f"Drone {drone_id}: camera decode failed ({e})",
                    throttle_duration_sec=10.0,
                )
        return cb

    def _make_ultrasonic_cb(self, drone_id):
        def cb(msg: LaserScan):
            # Clamp infinite (no-obstacle-detected) readings to range_max,
            # same convention as the LiDAR callback. An all-infinite
            # reading is still a REAL, valid measurement (open space) --
            # it must not be silently discarded, or drones with nothing
            # nearby would never complete their local-sensing fusion.
            max_r = msg.range_max if msg.range_max > 0 else 4.0
            ranges = np.array(msg.ranges, dtype=float)
            ranges = np.where(np.isfinite(ranges), ranges, max_r)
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

            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = f'drone{i}'

            g_msg = GlobalSensing()
            g_msg.header = header
            g_msg.drone_id = i
            g_msg.lidar_sectors = self.lidar_sectors[i].astype(np.float32).tolist()
            g_msg.camera_mean_rgb = self.camera_rgb_mean[i].astype(np.float32).tolist()

            l_msg = LocalSensing()
            l_msg.header = header
            l_msg.drone_id = i
            l_msg.ultrasonic_range = float(self.ultrasonic_min[i])
            l_msg.linear_acceleration = self.imu_accel[i].astype(np.float32).tolist()
            l_msg.angular_velocity = self.imu_gyro[i].astype(np.float32).tolist()
            l_msg.magnetic_field = self.imu_mag[i].astype(np.float32).tolist()

            f_msg = WhiteboardState()
            f_msg.header = header
            f_msg.drone_id = i
            f_msg.global_sensing = g_msg
            f_msg.local_sensing = l_msg

            self.global_pub.publish(g_msg)
            self.local_pub.publish(l_msg)
            self.fused_pub.publish(f_msg)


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
