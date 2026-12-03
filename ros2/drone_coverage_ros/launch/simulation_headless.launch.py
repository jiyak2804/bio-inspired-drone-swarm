#!/usr/bin/env python3
"""
simulation_headless.launch.py
===============================
Same as simulation.launch.py, EXCEPT it does not start its own Gazebo
instance. Use this when a Gazebo server is already running headless
(started separately via `gz sim -s -r <world>`, e.g. for RTF/performance
reasons -- see project notes on GUI rendering tanking real-time factor).

This launch file only spawns the 6 drones and starts the ROS2<->Gazebo
bridges against whatever world is already up. `ros_gz_sim create` talks
to the running server's spawn service directly -- it does not care
whether that server was started by a launch file or manually.

Usage:
    # Terminal 1 (start once, leave running):
    gz sim -s -r ~/drone_coverage_ros/worlds/coverage_arena.sdf

    # Terminal 2:
    ros2 launch ~/drone_coverage_ros/launch/simulation_headless.launch.py
"""

import os
from launch import LaunchDescription
from launch_ros.actions import Node

N_DRONES = 6
DRONE_COLORS = ["red", "cyan", "lime", "orange", "magenta", "yellow"]

DRONE_STARTS_XY = [(4, 4), (4, 6), (6, 4), (6, 6), (5, 4), (5, 6)]
SPAWN_Z = 2.0


def generate_launch_description():
    models_dir = os.path.expanduser('~/drone_coverage_ros/models')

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
                f'/model/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                f'/{name}/pose@geometry_msgs/msg/Pose[gz.msgs.Pose',
                f'/{name}/lidar/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                f'/{name}/ultrasonic/range@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                f'/{name}/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU',
                f'/{name}/imu/mag@sensor_msgs/msg/MagneticField[gz.msgs.Magnetometer',
                f'/{name}/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            ],
            output='screen'
        )

    actions = []  # NOTE: no gz_sim entry here -- server already running

    for i in range(N_DRONES):
        n = i + 1
        name = f'drone{n}'
        color = DRONE_COLORS[i]
        x, y = DRONE_STARTS_XY[i]

        actions.append(spawn_drone(name, f'{name}_{color}.sdf', x, y, SPAWN_Z))
        actions.append(create_bridge(name))

    return LaunchDescription(actions)
