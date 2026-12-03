#!/usr/bin/env python3
"""
firefly_planner_node.py
=========================
Tier 1 (Global Planner) of the 3-tier architecture. Wraps fa_coverage.py's
FireflyPlanner unchanged -- same class, same optimize()/get_best_waypoints()
calls, same default goal cluster -- so results are directly comparable to
the original NumPy-only runs (e.g. interactive_3d_view.html).

Sequence:
    1. Wait for one real pose message from each of the 6 drones.
    2. Run FireflyPlanner.optimize() ONCE, synchronously (matches the
       architecture: FA runs once at episode start, not repeatedly).
    3. Publish each drone's resulting waypoint list as a nav_msgs/Path,
       latched (transient local) so any node that starts later still
       receives the last computed plan.
    4. Print the full coverage/path/battery/overlap stats to the console
       for demo purposes.

Requires fa_coverage.py to be importable -- this script adds its own
directory to sys.path, so keep fa_coverage.py in the same folder as
this file (~/drone_coverage_ros/nodes/).
"""

import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Pose, PoseStamped
from nav_msgs.msg import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fa_coverage import FireflyPlanner  # noqa: E402

N_DRONES = 6
N_WAYPOINTS = 20     # matches generate_interactive_3d.py's actual working invocation
N_FIREFLIES = 50
MAX_ITER = 70
CRUISE_Z = 6.0

# Kept identical to fa_coverage.py's own defaults / generate_interactive_3d.py's
# explicit goal_positions -- the original, tested target cluster.
GOAL_POSITIONS = np.array([
    [94.0, 94.0, CRUISE_Z],
    [94.0, 96.0, CRUISE_Z],
    [96.0, 94.0, CRUISE_Z],
    [96.0, 96.0, CRUISE_Z],
    [95.0, 94.0, CRUISE_Z],
    [95.0, 96.0, CRUISE_Z],
])


class FireflyPlannerNode(Node):
    def __init__(self):
        super().__init__('firefly_planner_node')

        self.start_positions = {i: None for i in range(1, N_DRONES + 1)}
        self._subs = []
        for i in range(1, N_DRONES + 1):
            sub = self.create_subscription(
                Pose, f'/drone{i}/pose', self._make_pose_cb(i), 10
            )
            self._subs.append(sub)

        # Latched (transient local) QoS: a node that subscribes to
        # /droneN/waypoints AFTER this planner has already finished
        # running will still receive the last published path, rather
        # than needing to be already-listening at the exact moment of
        # publish. Important since FA only runs once, briefly, at startup.
        latched_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pubs = {
            i: self.create_publisher(Path, f'/drone{i}/waypoints', latched_qos)
            for i in range(1, N_DRONES + 1)
        }

        self.get_logger().info("Firefly planner node online. Waiting for all 6 drone poses...")
        self.timer = self.create_timer(0.5, self._check_ready)
        self._planned = False

    def _make_pose_cb(self, drone_id):
        def cb(msg: Pose):
            self.start_positions[drone_id] = (msg.position.x, msg.position.y, CRUISE_Z)
        return cb

    def _check_ready(self):
        if self._planned:
            return
        if all(v is not None for v in self.start_positions.values()):
            self.timer.cancel()
            self._run_firefly()
            self._planned = True

    def _run_firefly(self):
        start_arr = np.array([self.start_positions[i] for i in range(1, N_DRONES + 1)])
        self.get_logger().info(f"Start positions captured:\n{start_arr}")

        self.get_logger().info(
            f"Running Firefly Algorithm ({N_FIREFLIES} fireflies x {MAX_ITER} iterations)..."
        )
        t0 = time.time()
        fa = FireflyPlanner(
            n_drones=N_DRONES,
            n_waypoints=N_WAYPOINTS,
            n_fireflies=N_FIREFLIES,
            max_iter=MAX_ITER,
            start_positions=start_arr,
            goal_positions=GOAL_POSITIONS,
        )
        fa.optimize(verbose=True)
        waypoints = fa.get_best_waypoints()  # shape (N_DRONES, N_WAYPOINTS, 3)
        elapsed = time.time() - t0

        stats = fa.get_coverage_stats()
        self.get_logger().info(f"\n{'='*50}")
        self.get_logger().info(f"  FIREFLY ALGORITHM COMPLETE  ({elapsed:.1f}s)")
        self.get_logger().info(f"{'='*50}")
        self.get_logger().info(f"  Coverage ratio    : {stats['coverage_ratio']*100:.2f}%")
        self.get_logger().info(f"  Total path length : {stats['total_path_length']:.2f} m")
        self.get_logger().info(f"  Battery estimate  : {stats['total_battery']:.2f} units")
        self.get_logger().info(f"  Path overlap      : {stats['overlap_ratio']*100:.2f}%")
        self.get_logger().info(f"{'='*50}\n")

        for i in range(N_DRONES):
            drone_id = i + 1
            path_msg = Path()
            path_msg.header.stamp = self.get_clock().now().to_msg()
            path_msg.header.frame_id = 'world'
            for wp in waypoints[i]:
                pose_st = PoseStamped()
                pose_st.header = path_msg.header
                pose_st.pose.position.x = float(wp[0])
                pose_st.pose.position.y = float(wp[1])
                pose_st.pose.position.z = float(wp[2])
                pose_st.pose.orientation.w = 1.0
                path_msg.poses.append(pose_st)
            self.path_pubs[drone_id].publish(path_msg)
            self.get_logger().info(f"  Published /drone{drone_id}/waypoints "
                                    f"({len(path_msg.poses)} waypoints)")

        # Also cache to disk, matching the original fa_waypoints.npy convention,
        # in case another script/node wants to load it directly rather than
        # via ROS2 topics.
        cache_dir = os.path.expanduser('~/drone_coverage_ros/dataset')
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, 'fa_waypoints.npy')
        np.save(cache_path, waypoints)
        self.get_logger().info(f"  Cached waypoints -> {cache_path}")


def main(args=None):
    rclpy.init(args=args)
    node = FireflyPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
