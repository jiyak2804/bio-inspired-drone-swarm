#!/usr/bin/env python3
"""
simulation.launch.py
=====================
Spawns the coverage_arena world (Stage 1) with all 6 sensor-equipped
drones (Stage 2), and bridges every relevant topic between Gazebo and
ROS2.

WHY THIS STRUCTURE:
Gazebo and ROS2 are two completely separate messaging systems -- nothing
crosses between them automatically. Every single topic that needs to be
visible on the ROS2 side has to be explicitly declared in a
ros_gz_bridge parameter_bridge call, with the correct direction:

  Gazebo -> ROS2 (sensors, ground-truth pose):
    the sensor SDF/plugin is the source of truth; ROS2 nodes just listen.

  ROS2 -> Gazebo (cmd_vel):
    a ROS2 node (later: the PPO inference node) decides the action;
    Gazebo's VelocityControl plugin is what actually moves the drone.

Bridge direction syntax reminder (ros_gz_bridge):
    topic@ros_type[gz_type   ->  GZ to ROS
    topic@ros_type]gz_type   ->  ROS to GZ
    topic@ros_type@gz_type   ->  both directions (rarely needed here)
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

N_DRONES = 6
DRONE_COLORS = ["red", "cyan", "lime", "orange", "magenta", "yellow"]

# Matches DRONE_STARTS_XY in multi_drone_coverage_env.py -- keeping the
# spawn layout consistent with the original NumPy environment so results
# are comparable between the two.
DRONE_STARTS_XY = [(4, 4), (4, 6), (6, 4), (6, 6), (5, 4), (5, 6)]
SPAWN_Z = 2.0  # comfortably above the 0.66m-3.48m terrain height range


def generate_launch_description():
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    # Adjust this path if your workspace is laid out differently --
    # this points at the world file generated in Stage 1.
    world_path = os.path.expanduser(
        '~/drone_coverage_ros/worlds/coverage_arena.sdf'
    )
    models_dir = os.path.expanduser('~/drone_coverage_ros/models')

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r {world_path}'}.items()
    )

    def spawn_drone(name, filename, x, y, z):
        return Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-name', name,
                '-file', os.path.join(models_dir, filename),
                '-x', str(x), '-y', str(y), '-z', str(z),
                '-world', 'coverage_arena',
            ],
            output='screen'
        )

    def create_bridge(name):
        return Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                # ROS2 -> Gazebo: velocity commands (from PPO inference node, later)
                f'/model/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',

                # Gazebo -> ROS2: ground-truth pose. NOTE: topic name is
                # /{name}/pose (no /model/ prefix) -- this matches
                # PosePublisher's auto-derived naming from the model name,
                # same pattern confirmed working on the earlier project.
                f'/{name}/pose@geometry_msgs/msg/Pose[gz.msgs.Pose',

                # Gazebo -> ROS2: all 4 sensors, using the exact topic
                # strings hardcoded in each drone's SDF from Stage 2.
                f'/{name}/lidar/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                f'/{name}/ultrasonic/range@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                f'/{name}/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU',
                f'/{name}/imu/mag@sensor_msgs/msg/MagneticField[gz.msgs.Magnetometer',
                f'/{name}/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            ],
            output='screen'
        )

    actions = [gz_sim]

    for i in range(N_DRONES):
        n = i + 1
        name = f'drone{n}'
        color = DRONE_COLORS[i]
        x, y = DRONE_STARTS_XY[i]

        actions.append(spawn_drone(name, f'{name}_{color}.sdf', x, y, SPAWN_Z))
        actions.append(create_bridge(name))

    return LaunchDescription(actions)
