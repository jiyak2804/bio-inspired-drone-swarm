# Local sensing: Ultrasonic + IMU (9-DOF: 3 accel + 3 gyro + 3 mag)
std_msgs/Header header
int32 drone_id
float32 ultrasonic_range      # forward proximity, min range
float32[3] linear_acceleration
float32[3] angular_velocity
float32[3] magnetic_field
