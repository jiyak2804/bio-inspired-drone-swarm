# Global sensing: LiDAR + Camera
std_msgs/Header header
int32 drone_id
float32[8] lidar_sectors      # min range per 45-degree sector (360 total)
float32[3] camera_mean_rgb    # mean R,G,B from camera (lightweight visual summary)
