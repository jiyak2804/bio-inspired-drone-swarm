#!/usr/bin/env python3
"""
coverage_tracker_node.py
==========================
The shared "whiteboard" coverage map. Subscribes to all 6 drones' ground-
truth pose topics, and marks cells within sensor_radius of any drone's
current position as covered -- identical logic to
MultiDroneCoverageEnv._update_coverage() in the original NumPy
environment, so behavior matches between training and this ROS2
deployment.

Publishes:
    /coverage/grid    nav_msgs/OccupancyGrid   -- full grid, for RViz + planners
    /coverage/ratio    std_msgs/Float32         -- fraction covered [0.0-1.0]

Subscribes:
    /drone1/pose ... /drone6/pose   geometry_msgs/Pose

WHY POSE-BASED, NOT VISION-BASED:
Coverage here is "was a drone's downward sensor footprint over this
cell" -- a pure radius check against known drone position, matching
the original environment's design. It is not an image-processing
problem, so no camera data is needed for this node specifically.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from nav_msgs.msg import OccupancyGrid, MapMetaData
from std_msgs.msg import Float32
from builtin_interfaces.msg import Time as TimeMsg

N_DRONES = 6
GRID_X = 100
GRID_Y = 100
SENSOR_RADIUS = 3.5   # matches COVERAGE_SENSOR_RADIUS in multi_drone_coverage_env.py
RESOLUTION = 1.0       # meters per cell -- matches the raw array-index coordinate
                        # system confirmed working in Stage 3 (drone at x=4 sits at
                        # array index 4, no scaling needed)
PUBLISH_RATE_HZ = 2.0  # grid publish rate; pose updates are processed as they arrive,
                        # this just controls how often the full grid snapshot goes out


class CoverageTracker(Node):
    def __init__(self):
        super().__init__('coverage_tracker')

        # Boolean grid, identical semantics to self.coverage_grid in
        # multi_drone_coverage_env.py: True = has been covered by some
        # drone's sensor footprint at some point (does not un-cover).
        self.coverage_grid = np.zeros((GRID_X, GRID_Y), dtype=bool)

        # Precompute cell-center coordinates once, matching
        # MultiDroneCoverageEnv.__init__'s cell_centers setup.
        xs = np.arange(GRID_X) + 0.5
        ys = np.arange(GRID_Y) + 0.5
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        self.cell_centers = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (GX*GY, 2)
        self.sensor_radius_sq = SENSOR_RADIUS ** 2

        self.drone_positions = {i: None for i in range(1, N_DRONES + 1)}

        # One subscription per drone -- can't loop-generate these cleanly
        # in Python due to closure-over-loop-variable pitfalls, so built
        # explicitly via a small factory function instead.
        for i in range(1, N_DRONES + 1):
            self.create_subscription(
                Pose,
                f'/drone{i}/pose',
                self._make_pose_callback(i),
                10
            )

        self.grid_pub = self.create_publisher(OccupancyGrid, '/coverage/grid', 10)
        self.ratio_pub = self.create_publisher(Float32, '/coverage/ratio', 10)

        self.timer = self.create_timer(1.0 / PUBLISH_RATE_HZ, self._publish_grid)

        self.get_logger().info(
            f"Coverage tracker online: {N_DRONES} drones, "
            f"{GRID_X}x{GRID_Y} grid, sensor_radius={SENSOR_RADIUS}m"
        )

    def _make_pose_callback(self, drone_id):
        def callback(msg: Pose):
            self.drone_positions[drone_id] = (msg.position.x, msg.position.y)
            self._update_coverage(msg.position.x, msg.position.y)
        return callback

    def _update_coverage(self, x: float, y: float):
        """
        Marks cells within sensor_radius of (x, y) as covered.
        Direct port of MultiDroneCoverageEnv._update_coverage() --
        vectorized distance check against all cell centers, matching
        the original environment's approach exactly rather than
        reimplementing with different logic.
        """
        pos = np.array([x, y])
        diffs = self.cell_centers - pos.reshape(1, 2)
        dists_sq = (diffs ** 2).sum(axis=1)
        hits = np.where(dists_sq <= self.sensor_radius_sq)[0]
        for h in hits:
            xi = h // GRID_Y
            yi = h % GRID_Y
            self.coverage_grid[xi, yi] = True

    def _publish_grid(self):
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'  # NOTE: no TF broadcaster exists yet for this
                                         # project (unlike the earlier PX4 project's
                                         # uav_tf_broadcaster.py) -- RViz visualization
                                         # of this topic will need that added later.

        msg.info = MapMetaData()
        msg.info.resolution = RESOLUTION
        msg.info.width = GRID_X
        msg.info.height = GRID_Y
        msg.info.origin.position.x = 0.0
        msg.info.origin.position.y = 0.0
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0

        # OccupancyGrid data is row-major, y-then-x per the standard --
        # 100 = "covered" (repurposing the "occupied" semantic for
        # visualization purposes only), 0 = "not yet covered".
        flat = np.zeros(GRID_X * GRID_Y, dtype=np.int8)
        grid_transposed = self.coverage_grid.T  # OccupancyGrid expects row-major (y, x)
        flat_data = np.where(grid_transposed.flatten(), 100, 0).astype(np.int8)
        msg.data = flat_data.tolist()

        self.grid_pub.publish(msg)

        ratio = float(self.coverage_grid.sum()) / (GRID_X * GRID_Y)
        ratio_msg = Float32()
        ratio_msg.data = ratio
        self.ratio_pub.publish(ratio_msg)


def main(args=None):
    rclpy.init(args=args)
    node = CoverageTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
