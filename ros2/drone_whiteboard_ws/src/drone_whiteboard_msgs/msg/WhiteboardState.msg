# Fused state -- combines GlobalSensing and LocalSensing for one drone
# at one instant. Published to the shared /whiteboard/fused_state topic
# alongside the standalone global_sensing/local_sensing topics.
std_msgs/Header header
int32 drone_id
GlobalSensing global_sensing
LocalSensing local_sensing
