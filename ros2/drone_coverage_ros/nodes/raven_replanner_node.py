#!/usr/bin/env python3
"""
raven_replanner_node.py
==========================
Tier 2 (Adaptive Replanner) of the 3-tier architecture. Wraps
ra_coverage.py's RavenReplanner unchanged. Periodically (every
REPLAN_INTERVAL_SEC) recomputes each drone's remaining waypoints based
on live position and the current shared coverage grid, then republishes
to the same /droneN/waypoints topics the Firefly planner (Stage 5)
originally populated -- overwriting the tail of the mission plan with
an updated one, matching the architecture's "adaptive mid-level planner"
role.

Requires ra_coverage.py to be importable -- keep it in the same folder
as this file (~/drone_coverage_ros/nodes/), same pattern as Stage 5.

NOTE ON TIMING: the original NumPy pipeline described RA as running
"every REPLAN_INTERVAL steps" -- a discrete-simulation-step concept.
In this continuous-time ROS2 deployment there is no fixed "step", so a
wall-clock timer is the natural equivalent.

NOTE ON DEMONSTRATING THIS STAGE ALONE: without a controller (Stage 7,
not yet built) actually flying the drones between replans, they remain
stationary at spawn, so each replan will start from the same point.
This is expected -- it proves the node's mechanics work correctly; it
becomes meaningfully adaptive once drones are actually moving.
"""

import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Pose, PoseStamped
from nav_msgs.msg import Path, OccupancyGrid
from std_msgs.msg import Float32

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ra_coverage import RavenReplanner  # noqa: E402

N_DRONES = 6
GRID_X = 100
GRID_Y = 100
CRUISE_Z = 6.0
N_RAVENS = 20            # matches ra_coverage.py's own defaults
MAX_ITER = 30
N_REMAINING_WAYPOINTS = 8
REPLAN_INTERVAL_SEC = 20.0

# Must match firefly_planner_node.py's GOAL_POSITIONS exactly -- both
# tiers need to agree on where the mission is actually headed.
GOAL_POSITIONS = np.array([
    [94.0, 94.0, CRUISE_Z],
    [94.0, 96.0, CRUISE_Z],
    [96.0, 94.0, CRUISE_Z],
    [96.0, 96.0, CRUISE_Z],
    [95.0, 94.0, CRUISE_Z],
    [95.0, 96.0, CRUISE_Z],
])


class RavenReplannerNode(Node):
    def __init__(self):
        super().__init__('raven_replanner_node')

        self.positions = {i: None for i in range(1, N_DRONES + 1)}
        self.coverage_grid = np.zeros((GRID_X, GRID_Y), dtype=bool)
        self.latest_ratio = 0.0

        for i in range(1, N_DRONES + 1):
            self.create_subscription(
                Pose, f'/drone{i}/pose', self._make_pose_cb(i), 10
            )

        self.create_subscription(OccupancyGrid, '/coverage/grid', self._grid_cb, 10)
        self.create_subscription(Float32, '/coverage/ratio', self._ratio_cb, 10)

        latched_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pubs = {
            i: self.create_publisher(Path, f'/drone{i}/waypoints', latched_qos)
            for i in range(1, N_DRONES + 1)
        }

        self.replanner = RavenReplanner(
            n_drones=N_DRONES,
            grid_x=GRID_X,
            grid_y=GRID_Y,
            cruise_z=CRUISE_Z,
            n_ravens=N_RAVENS,
            max_iter=MAX_ITER,
            goal_positions=GOAL_POSITIONS,
        )

        self.replan_count = 0
        self.timer = self.create_timer(REPLAN_INTERVAL_SEC, self._maybe_replan)

        self.get_logger().info(
            f"Raven replanner online. Will replan every {REPLAN_INTERVAL_SEC:.0f}s "
            f"once all 6 drone poses and the coverage grid are available."
        )

    def _make_pose_cb(self, drone_id):
        def cb(msg: Pose):
            self.positions[drone_id] = (msg.position.x, msg.position.y, msg.position.z)
        return cb

    def _grid_cb(self, msg: OccupancyGrid):
        """
        Reconstructs the boolean [x, y] coverage grid from the published
        OccupancyGrid message.

        IMPORTANT: OccupancyGrid.data is row-major (height, width) = (y, x),
        the TRANSPOSE of this project's [x, y] indexing convention (the
        same convention coverage_tracker_node.py, multi_drone_coverage_env.py,
        and ra_coverage.py's coverage_grid parameter all use). Getting this
        conversion backwards would silently swap X/Y for every coverage
        decision RA makes -- reshape to (height, width) first, THEN
        transpose back to [x, y], not the other way around.
        """
        arr = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        self.coverage_grid = (arr == 100).T  # -> shape (GRID_X, GRID_Y), [x, y]

    def _ratio_cb(self, msg: Float32):
        self.latest_ratio = msg.data

    def _maybe_replan(self):
        if any(v is None for v in self.positions.values()):
            self.get_logger().warn("Not all drone poses received yet -- skipping this replan cycle.")
            return

        current_positions = np.array([self.positions[i] for i in range(1, N_DRONES + 1)])

        self.replan_count += 1
        self.get_logger().info(
            f"\n[Replan #{self.replan_count}] Current coverage: {self.latest_ratio*100:.2f}% "
            f"| Running Raven Roosting ({N_RAVENS} ravens x {MAX_ITER} iterations)..."
        )

        new_waypoints = self.replanner.replan(
            current_positions=current_positions,
            coverage_grid=self.coverage_grid,
            n_remaining_waypoints=N_REMAINING_WAYPOINTS,
        )  # shape (N_DRONES, N_REMAINING_WAYPOINTS, 3)

        for i in range(N_DRONES):
            drone_id = i + 1
            path_msg = Path()
            path_msg.header.stamp = self.get_clock().now().to_msg()
            path_msg.header.frame_id = 'world'
            for wp in new_waypoints[i]:
                pose_st = PoseStamped()
                pose_st.header = path_msg.header
                pose_st.pose.position.x = float(wp[0])
                pose_st.pose.position.y = float(wp[1])
                pose_st.pose.position.z = float(wp[2])
                pose_st.pose.orientation.w = 1.0
                path_msg.poses.append(pose_st)
            self.path_pubs[drone_id].publish(path_msg)

        self.get_logger().info(
            f"[Replan #{self.replan_count}] Done -- republished all 6 /droneN/waypoints "
            f"with {N_REMAINING_WAYPOINTS} updated waypoints each."
        )


def main(args=None):
    rclpy.init(args=args)
    node = RavenReplannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
