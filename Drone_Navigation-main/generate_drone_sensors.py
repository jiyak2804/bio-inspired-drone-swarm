#!/usr/bin/env python3
"""
generate_drone_sensors.py
===========================
Generates one sensor-equipped drone SDF model file per drone (6 total),
each with uniquely-namespaced sensor topics.

WHY PER-DRONE FILES INSTEAD OF ONE SHARED MODEL:
Gazebo sensor <topic> tags are set at the model-definition level, not
auto-namespaced per spawned instance the way ROS2 node namespaces work.
If all 6 drones used the exact same SDF file, all 6 LiDARs would try to
publish to the identical topic name, and there would be no way to tell
which drone's data was which -- this is the same class of naming
collision we hit and fixed today with pose topics on the earlier project.
Generating 6 distinct files, each with drone-specific topic strings baked
in, avoids that entirely.

Topic convention (matches the "common whiteboard" naming scheme):
    /drone{N}/lidar/scan          sensor_msgs/LaserScan
    /drone{N}/ultrasonic/range    sensor_msgs/Range
    /drone{N}/imu/data            sensor_msgs/Imu       (accel + gyro)
    /drone{N}/imu/mag             sensor_msgs/MagneticField
    /drone{N}/camera/image_raw    sensor_msgs/Image
    /drone{N}/pose                geometry_msgs/Pose     (ground truth, sim-only)

Usage:
    python3 generate_drone_sensors.py --output /path/to/drone_coverage_ros/models
"""

import os
import argparse

N_DRONES = 6
DRONE_COLORS = ["red", "cyan", "lime", "orange", "magenta", "yellow"]

SDF_TEMPLATE = """<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="drone_{n}">
    <include merge="true">
      <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/X4 UAV Config 1</uri>
    </include>

    <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
      <link_name>base_link</link_name>
    </plugin>
    <plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher">
      <publish_model_pose>true</publish_model_pose>
      <publish_link_pose>false</publish_link_pose>
      <publish_nested_model_pose>false</publish_nested_model_pose>
      <use_pose_vector_msg>false</use_pose_vector_msg>
      <update_frequency>20</update_frequency>
    </plugin>

    <link name="sensor_link">
      <pose>0 0 0.12 0 0 0</pose>

      <visual name="body_tag_vis">
        <geometry><sphere><radius>0.07</radius></sphere></geometry>
        <material>
          <ambient>{color_rgb} 1</ambient>
          <diffuse>{color_rgb} 1</diffuse>
          <emissive>{color_rgb} 1</emissive>
        </material>
      </visual>

      <!-- ============================================================
           LIDAR — global-ish, wide-FOV obstacle/drone awareness.
           360 degree horizontal sweep so PPO can react to threats
           approaching from any direction, not just forward.
           Gaussian noise stddev = 0.04, per spec.
      ============================================================= -->
      <sensor name="lidar" type="gpu_lidar">
        <topic>/drone{n}/lidar/scan</topic>
        <pose>0 0 0.05 0 0 0</pose>
        <always_on>1</always_on>
        <update_rate>10</update_rate>
        <lidar>
          <scan>
            <horizontal>
              <samples>180</samples>
              <resolution>1</resolution>
              <min_angle>-3.14159</min_angle>
              <max_angle>3.14159</max_angle>
            </horizontal>
          </scan>
          <range><min>0.15</min><max>12.0</max><resolution>0.01</resolution></range>
          <noise>
            <type>gaussian</type>
            <mean>0.0</mean>
            <stddev>0.04</stddev>
          </noise>
        </lidar>
      </sensor>

      <!-- ============================================================
           ULTRASONIC — local, short-range, narrow-beam safety sensor.
           Distinct sensing modality from LiDAR: represents "something
           is about to hit me right now" rather than broad situational
           awareness. Forward-facing, narrow FOV, short max range.
           Modeled as a narrow-beam lidar since SDF has no dedicated
           "ultrasonic" sensor type -- this is standard practice for
           simulating sonar-equivalent sensors in Gazebo.
      ============================================================= -->
      <sensor name="ultrasonic" type="gpu_lidar">
        <topic>/drone{n}/ultrasonic/range</topic>
        <pose>0.1 0 0 0 0 0</pose>
        <always_on>1</always_on>
        <update_rate>20</update_rate>
        <lidar>
          <scan>
            <horizontal>
              <samples>5</samples>
              <resolution>1</resolution>
              <min_angle>-0.17</min_angle>
              <max_angle>0.17</max_angle>
            </horizontal>
          </scan>
          <range><min>0.02</min><max>4.0</max><resolution>0.01</resolution></range>
        </lidar>
      </sensor>

      <!-- ============================================================
           IMU — accelerometer (3) + gyroscope (3). Gazebo's native imu
           sensor type covers these two triads; magnetometer is a
           separate sensor tag below to reach the full 9-DOF spec.
      ============================================================= -->
      <sensor name="imu_sensor" type="imu">
        <topic>/drone{n}/imu/data</topic>
        <always_on>1</always_on>
        <update_rate>50</update_rate>
      </sensor>

      <!-- Magnetometer — the remaining 3-DOF to complete 9-DOF IMU -->
      <sensor name="magnetometer_sensor" type="magnetometer">
        <topic>/drone{n}/imu/mag</topic>
        <always_on>1</always_on>
        <update_rate>50</update_rate>
      </sensor>

      <!-- ============================================================
           CAMERA — forward RGB, visual context / demo recording.
      ============================================================= -->
      <sensor name="camera_front" type="camera">
        <topic>/drone{n}/camera/image_raw</topic>
        <pose>0.08 0 0 0 0 0</pose>
        <always_on>1</always_on>
        <update_rate>15</update_rate>
        <camera>
          <horizontal_fov>1.5</horizontal_fov>
          <image><width>320</width><height>240</height></image>
          <clip><near>0.1</near><far>100</far></clip>
        </camera>
      </sensor>

    </link>
    <joint name="sensor_joint" type="fixed">
      <parent>__model__</parent>
      <child>sensor_link</child>
    </joint>

  </model>
</sdf>
"""

# Approximate RGB values matching each drone's color name, for the visual body tag
COLOR_RGB = {
    "red":     "1.0 0.0 0.0",
    "cyan":    "0.0 1.0 1.0",
    "lime":    "0.2 1.0 0.2",
    "orange":  "1.0 0.5 0.0",
    "magenta": "1.0 0.0 1.0",
    "yellow":  "1.0 1.0 0.0",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Output directory for the generated drone SDF files")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    for i in range(N_DRONES):
        n = i + 1
        color = DRONE_COLORS[i]
        sdf = SDF_TEMPLATE.format(n=n, color_rgb=COLOR_RGB[color])
        out_path = os.path.join(args.output, f"drone_{n}_{color}.sdf")
        with open(out_path, "w") as f:
            f.write(sdf)
        print(f"[drone_{n}] Saved -> {out_path}  (color: {color})")

    print(f"\n[done] Generated {N_DRONES} drone models with sensor topics:")
    print("  /drone{N}/lidar/scan        (LaserScan, 360deg, noise=0.04)")
    print("  /drone{N}/ultrasonic/range  (LaserScan, narrow-beam, 4m range)")
    print("  /drone{N}/imu/data          (Imu, accel+gyro)")
    print("  /drone{N}/imu/mag           (MagneticField)")
    print("  /drone{N}/camera/image_raw  (Image)")
    print("  /drone{N}/pose              (Pose, ground truth)")


if __name__ == "__main__":
    main()
