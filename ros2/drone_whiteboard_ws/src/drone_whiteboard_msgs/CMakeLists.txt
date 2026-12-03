cmake_minimum_required(VERSION 3.8)
project(drone_whiteboard_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# This is the actual code-generation step -- rosidl reads each .msg file
# listed here and generates matching Python and C++ classes at build time.
# The generated Python classes are what sensor_fusion_whiteboard_node.py
# (in the separate drone_whiteboard package) will import from.
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/GlobalSensing.msg"
  "msg/LocalSensing.msg"
  "msg/WhiteboardState.msg"
  DEPENDENCIES std_msgs
)

ament_package()
