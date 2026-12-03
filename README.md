# Bio-Inspired Autonomous Multi-Drone Swarm System for Environmental Monitoring

Six drones cooperatively cover a 100 m × 100 m area with terrain, trees, rocks and moving obstacles, under wind, thermals, drag, wake turbulence, sensor noise, battery drain and motor wear. Control is split into three tiers: two bio-inspired planners (Firefly, Raven Roosting) and a reinforcement-learning flight controller (PPO). A ROS 2 sensor-fusion "whiteboard" collects LiDAR, camera, ultrasonic and 9-DOF IMU data from every drone.

| Stage | What it delivers | Status |
|---|---|---|
| Foundation | 3-D physics environment, terrain + obstacle generation, Firefly planner, Raven replanner, 2-D/3-D visualisation | Done |
| 7 | 6-drone PPO trained from scratch; live ROS 2 / Gazebo deployment; sensor-fusion whiteboard (custom ROS 2 messages); FA/RA–PPO action blending | Done (tag `v1.0-stage7`) |
| 8 | On-board sensors (LiDAR, ultrasonic, IMU) as PPO inputs; LiDAR-based safety layer; warm-started policy; 10-seed final evaluation | Done (tag `v2.0`) |

---

## Architecture

```mermaid
flowchart LR
    FA["Tier 1: Firefly Algorithm<br/>global plan (once)"] --> RA["Tier 2: Raven Roosting<br/>replan every 150 steps"]
    RA --> BL["Action blend<br/>(1-α)·PPO + α·waypoint"]
    PPO["Tier 3: PPO policy<br/>every step"] --> BL
    BL --> D["6 drones"]
    D --> S["On-board sensors<br/>LiDAR · camera · ultrasonic · IMU"]
    S --> WB["ROS 2 whiteboard<br/>/whiteboard/fused_state"]
    S -. "Stage 8" .-> PPO
```

- **Firefly Algorithm (FA)** – fireflies move toward brighter ones; brightness = predicted coverage. Produces each drone's waypoints at mission start.
- **Raven Roosting (RA)** – periodically re-optimises the remaining waypoints from the shared coverage map.
- **PPO** – Proximal Policy Optimization (Stable-Baselines3). Observes each drone's state (and, from Stage 8, its sensors) and outputs a 3-D velocity command per drone, every step.
- **Blending** – `final = clip((1-α)·ppo + α·waypoint, -1, 1)`, α = 0.1 in the final system (the original default was 0.35; see the α sweep below). This is inference-time blending; the policy itself was not trained on the plan.

Two simulators are used:

| | NumPy environment (`Drone_Navigation-main/`) | ROS 2 + Gazebo (`ros2/`) |
|---|---|---|
| Purpose | Training and all quantified results | Live end-to-end deployment check |
| Speed | ~700–900 steps/s (8 parallel envs) | 1–20 % real-time on the development laptop |
| Sensors | Simulated LiDAR / ultrasonic / accelerometer (Stage 8) | Gazebo LiDAR, camera, ultrasonic, IMU, magnetometer |

---

## Results

### Stage 7 – PPO controller (original report, one full mission with α = 0.35)

| Metric | Result |
|---|---|
| Final coverage | 98.86 % |
| Total path length (6 drones) | 11,170.0 m |
| Total battery used | 1,951.7 units |
| Total "collisions" (obstacle hits + drone-drone separation < 1.8 m) | 216 |
| Mission length | 1,999 / 2,000 steps |
| Policy | PPO checkpoint at 2,380,000 steps (best evaluation reward 21,091.84) |

Training ran to ~4.37 M steps on 8 parallel CPU environments. Evaluation reward peaked at 2.38 M; after that the action standard deviation grew from 1.25 to 12.8 (entropy runaway) without reward gains, so the 2.38 M checkpoint is the final policy. The 216 "collisions" above count drone-drone close passes together with obstacle hits; the 10-seed evaluation below reports them separately. `models/ppo_multi_drone_final.zip`, `models/best_model_multi/best_model.zip` and `models/checkpoints_multi/ppo_multi_drone_2380000_steps.zip` contain identical weights.

### Stage 8 – sensor-aware PPO

The policy input grows from 84 to 156 values: per drone, 8 LiDAR sectors, 1 ultrasonic range and 3 accelerometer axes are added to the 14 state values. The Stage 7 network was widened (Net2Net-style warm start: sensor weights start at zero, so the new policy starts as the Stage 7 policy) and fine-tuned for 2.05 M steps with a proximity penalty and a LiDAR-based safety override. A copy trained from zero was run for comparison.

**Final evaluation**: 13 setups on the same 10 seeds (100–109), 2,000-step missions. Means shown; full table with standard deviations in `results/stage8/eval_summary.md`, per-seed values in `eval_episodes.csv`.

| Setup | Coverage % | Steps to 95 % (seeds reaching it) | Obstacle hits | Close passes (< 1.8 m) | Safety overrides |
|---|---|---|---|---|---|
| Stage 7, exact-position safety, α = 0 | 99.52 | 871 (10/10) | 10.7 | 53.8 | 442 |
| Stage 7, LiDAR safety, α = 0 | 98.89 | 1,172 (10/10) | 4.3 | 48.8 | 1,341 |
| Stage 7, LiDAR safety, α = 0.1 | 98.69 | 1,200 (10/10) | 1.7 | 45.3 | 1,252 |
| Stage 7, LiDAR safety, α = 0.2 | 97.67 | 1,402 (10/10) | 0.3 | 33.7 | 1,151 |
| Stage 7, LiDAR safety, α = 0.35 | 87.92 | – (0/10) | 0.0 | 41.5 | 773 |
| Stage 8 trained from zero, α = 0 | 88.46 | 1,845 (4/10) | 0.1 | 115.2 | 1,067 |
| Stage 8 warm start, best checkpoint (1.4 M), α = 0 | 98.77 | 1,269 (10/10) | 0.2 | 61.3 | 1,348 |
| Stage 8 warm start, best checkpoint (1.4 M), α = 0.1 | 96.16 | 1,294 (7/10) | 1.5 | 42.2 | 1,545 |
| Stage 8 warm start, last checkpoint (2.05 M), α = 0 | 98.66 | 1,189 (10/10) | 6.2 | 52.9 | 1,390 |
| **Final system: Stage 8 last checkpoint + Firefly + Raven, α = 0.1** | **98.61** | **1,208 (10/10)** | **1.8** | **75.3** | **1,260** |

Findings (paired Wilcoxon tests over the 10 seeds):

- **Warm start vs. training from zero**: +10.3 coverage points, better on 10/10 seeds (p = 0.002); 54 fewer close passes (p = 0.01).
- **Stage 8 vs. Stage 7 with the same LiDAR safety** (α = 0): no significant difference in coverage (p = 0.70) or obstacle hits (p = 0.5). The sensor policy keeps Stage 7's performance while reading its own sensors; it is not measurably safer.
- **LiDAR vs. exact-position safety**: no significant difference in hits or close passes; the LiDAR rule intervenes ~3× more often and the survey is slower.
- **Blend weight α**: 0.1 vs. 0 is not significantly different; 0.35 costs ~11 coverage points on every seed (p = 0.002). Higher α lowers obstacle hits, so α trades coverage for safety.
- The final system uses the last Stage 8 checkpoint because it reached 95 % on 10/10 seeds at α = 0.1 (the best-by-training-eval checkpoint reached 7/10). This choice was made on the evaluation seeds, so the final-system numbers are slightly optimistic.
- Earlier 2–3 seed tests suggested "0 obstacle hits" and "LiDAR safety cuts close passes from 55 to 13"; neither held on 10 seeds.

Charts: `results/stage8/coverage_over_time.png`, `safety_breakdown.png`, `alpha_sweep.png`.

### Media

| File | Shows |
|---|---|
| `media/drone_coverage.mp4` | Foundation system (FA/RA sweep with autopilot), before PPO training |
| `media/drone_coverage_hierarchical.gif` | Stage 7: trained PPO + FA + RA blended mission |
| `media/sensor_ppo_mission.mp4` | Stage 8 final system: sensor PPO + FA + RA (α = 0.1), LiDAR rays, ultrasonic, safety overrides and drone-1 radar drawn |
| `media/interactive_3d_view.html` | Rotatable 3-D view of a mission (download and open in a browser) |

---

## Sensor-fusion whiteboard (ROS 2)

All six drones publish to the **same** shared topics; `drone_id` identifies the source.

| Message | Fields | From |
|---|---|---|
| `GlobalSensing` | header, drone_id, `lidar_sectors[8]` (min range per 45°), `camera_mean_rgb[3]` | LiDAR + camera |
| `LocalSensing` | header, drone_id, `ultrasonic_range`, `linear_acceleration[3]`, `angular_velocity[3]`, `magnetic_field[3]` | Ultrasonic + 9-DOF IMU |
| `WhiteboardState` | header, drone_id, nested `GlobalSensing` + `LocalSensing` | Fused |

Topics: `/whiteboard/global_sensing`, `/whiteboard/local_sensing`, `/whiteboard/fused_state` (5 Hz per drone).

---

## Repository layout

```
Drone_Navigation-main/      NumPy environment, planners, training, evaluation
  src/                      environments, FA, RA, visualisers
  dataset/                  terrain + obstacle maps (static_obstacles.npy = Gazebo world map)
  models/                   Stage 7 policy (+ Stage 8 policy in models/sensor_ppo/)
  train_multi_drone_ppo_fast.py   Stage 7 training (8 parallel envs)
  train_sensor_ppo.py             Stage 8 training (sensor inputs)
  test_sensor_env.py              Stage 8 environment tests
ros2/
  drone_coverage_ros/       Gazebo world, drone models, launch files, ROS 2 nodes
                            (nodes/sensor_fusion_whiteboard_node.py = early Float32MultiArray prototype)
  drone_whiteboard_ws/src/  drone_whiteboard_msgs (custom messages) + drone_whiteboard (fusion node)
results/                    training logs, evaluation outputs
media/                      videos and 3-D view
docs/                       Stage 7 results report
```

---

## Quick start (NumPy simulation)

```bash
cd Drone_Navigation-main
pip install -r requirements.txt          # Python 3.10+; MP4 export also needs ffmpeg

# Stage 7 mission: trained PPO + Firefly + Raven, saves a video
python src/visualize_multi_drone_hierarchical.py --blend-alpha 0.35
python src/visualize_multi_drone_hierarchical.py --blend-alpha 0.0   # pure PPO

# Stage 8
python test_sensor_env.py                                              # environment checks
python train_sensor_ppo.py --init-from-stage7 --timesteps 6000000 --n-envs 8   # warm-start training (stopped at 2.05 M)
python evaluate_final.py                                               # 13 setups x 10 seeds -> results/stage8/
python visualize_sensors.py --policy s8f --alpha 0.1                   # final-system video
```

Note: `train_multi_drone_ppo_fast.py` (Stage 7) regenerates a random obstacle map every episode and writes it to `dataset/static_obstacles.npy`. Back that file up before re-running it. The Stage 8 trainer generates maps in memory and never writes it.

## Live ROS 2 / Gazebo run

Tested on Ubuntu 24.04 (WSL2) with ROS 2 Rolling and Gazebo (`gz sim`). The ROS 2 files use fixed paths `~/drone_coverage_ros` and `~/Drone_Navigation-main`. From a clone, link them once:

```bash
ln -s "$PWD/ros2/drone_coverage_ros" ~/drone_coverage_ros
ln -s "$PWD/Drone_Navigation-main" ~/Drone_Navigation-main
```

Then one terminal each, `source /opt/ros/rolling/setup.bash` first:

```bash
# 1  Gazebo, headless, GPU (WSL2)
export GALLIUM_DRIVER=d3d12; export MESA_D3D12_DEFAULT_ADAPTER_NAME="Intel"
gz sim -s -r ~/drone_coverage_ros/worlds/coverage_arena.sdf
# 2  clock bridge (needed for use_sim_time)
ros2 run ros_gz_bridge parameter_bridge /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock
# 3  spawn drones + sensor / cmd_vel bridges
ros2 launch ~/drone_coverage_ros/launch/simulation_headless.launch.py
# 4-7  coverage tracker, Firefly, Raven, PPO
python3 ~/drone_coverage_ros/nodes/coverage_tracker_node.py
python3 ~/drone_coverage_ros/nodes/firefly_planner_node.py
python3 ~/drone_coverage_ros/nodes/raven_replanner_node.py
python3 ~/drone_coverage_ros/nodes/ppo_inference_node.py --ros-args -p use_sim_time:=true
# 8  whiteboard (build once: cd ros2/drone_whiteboard_ws && colcon build --symlink-install)
source ros2/drone_whiteboard_ws/install/setup.bash
ros2 run drone_whiteboard sensor_fusion_whiteboard_node --ros-args -p use_sim_time:=true
# check
ros2 topic echo /whiteboard/fused_state --once
```

---

## Engineering notes (issues found and fixed)

- Pre-existing PPO checkpoints were for a single-drone environment (18-dim observation); the 6-drone policy (84-dim) was trained from scratch.
- Training parallelised with `SubprocVecEnv` (8 CPU envs); overly frequent checkpointing (every ~5 k steps) cut throughput from ~350 to ~100 steps/s and was fixed.
- ROS 2 node replicates the environment's scripted take-off ("ascend gate"); otherwise drones never leave the ground.
- Velocity was first estimated with wall-clock time; under low real-time factor this is badly wrong. Fixed with `use_sim_time` and a `/clock` bridge.
- The training environment's avoidance override uses perfect obstacle knowledge; the ROS 2 node reproduces it from LiDAR (1.17 m trigger). Stage 8 moves training to the same LiDAR-based rule.
- Gazebo used software rendering (llvmpipe) inside WSL2 (0.01–0.1 % real-time); forcing the D3D12 driver restored GPU rendering.
- The original visualiser ran a second, independently randomised environment to produce PPO observations; fixed by building observations from the single real environment.
- Whiteboard: missing `/clock` bridge (timers never fired), double declaration of `use_sim_time`, and all-`inf` ultrasonic scans being discarded instead of treated as "open space".

## Limitations

- Gazebo cannot run the 6-drone mission in real time on the development laptop: 6 × (camera + 2 GPU LiDARs) = 18 rendered viewpoints per frame on an integrated GPU through WSL2. Gazebo is used to verify behaviour; quantified results come from the NumPy environment with the same policy.
- Camera fusion is a mean-RGB summary, not object detection. Camera, gyroscope and magnetometer are not policy inputs, because the NumPy environment has no images or attitude dynamics to simulate them faithfully.
- FA/RA influence PPO by inference-time blending only.
- With 10 seeds, the sensor inputs did not significantly reduce obstacle hits or close passes compared with Stage 7 + LiDAR safety.
- The final checkpoint was chosen on the evaluation seeds; a fresh seed set would give an unbiased estimate.
- The ROS 2 sensor node (`ppo_sensor_inference_node.py`) loads the final (last) checkpoint by default (set `S8_CHECKPOINT=best` for the 1.4 M one); it has been unit-tested but not yet run in a live Gazebo mission.
- Battery and wind values in the live ROS 2 controller are placeholders (no battery telemetry node, no wind sensor).

## Future work

- Retrain PPO with FA/RA waypoints in its observation (true hierarchical learning).
- Compare Firefly + Raven against other swarm planners (PSO, Grey Wolf Optimizer) in the same blending framework.
- Battery telemetry node; camera perception pipeline.

## License

MIT – see [LICENSE](LICENSE). This project extends an MIT-licensed multi-drone coverage codebase; the original copyright notice is kept in `LICENSE` as the license requires.
