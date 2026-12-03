#!/usr/bin/env bash
# sync_to_repo.sh -- copy the project into the GitHub repo folder.
#
# Only READS from your working folders and WRITES into the repo folder:
#   ~/Drone_Navigation-main         -> <repo>/Drone_Navigation-main
#   ~/drone_coverage_ros            -> <repo>/ros2/drone_coverage_ros
#   ~/drone_whiteboard_ws/src       -> <repo>/ros2/drone_whiteboard_ws/src
#
# Usage:   ./sync_to_repo.sh stage7     # Stage 7 baseline only (no Stage 8 files)
#          ./sync_to_repo.sh all        # everything, including Stage 8
set -euo pipefail

MODE="${1:-}"
if [[ "$MODE" != "stage7" && "$MODE" != "all" ]]; then
  echo "usage: $0 stage7|all"; exit 1
fi

T="$HOME/Drone_Navigation-main"
ROS="$HOME/drone_coverage_ros"
WB="$HOME/drone_whiteboard_ws/src"
R="$(cd "$(dirname "$0")" && pwd)"          # the repo = folder this script is in
KIT="$R/_kit"                                # README, docs etc. from the chat

echo "Repo folder : $R"
for d in "$T" "$ROS" "$WB"; do [[ -d "$d" ]] || { echo "missing: $d"; exit 1; }; done

mkdir -p "$R"/Drone_Navigation-main/{src,dataset,models/best_model_multi,models/checkpoints_multi} \
         "$R"/ros2/drone_whiteboard_ws "$R"/results/stage7 "$R"/media "$R"/docs

# ---- simulation code ------------------------------------------------------
cp "$T"/src/*.py "$R/Drone_Navigation-main/src/"
cp "$T"/*.py "$T/requirements.txt" "$R/Drone_Navigation-main/"
cp "$T"/dataset/*.npy "$R/Drone_Navigation-main/dataset/"

# ---- Stage 7 model (2.38M) -------------------------------------------------
cp "$T/models/ppo_multi_drone_final.zip" "$T/models/multi_drone_vecnorm.pkl" "$T/models/evaluations.npz" "$R/Drone_Navigation-main/models/"
cp "$T/models/best_model_multi/best_model.zip" "$R/Drone_Navigation-main/models/best_model_multi/"
cp "$T"/models/checkpoints_multi/*_2380000_steps.* "$R/Drone_Navigation-main/models/checkpoints_multi/"

# ---- logs + media ----------------------------------------------------------
cp "$T"/training_log.txt "$T"/training_log_resumed.txt "$R/results/stage7/"
for f in drone_coverage.mp4 drone_coverage_hierarchical.gif interactive_3d_view.html; do
  if [[ -f "$T/models/$f" ]]; then cp "$T/models/$f" "$R/media/"; fi
done

# ---- ROS 2 -----------------------------------------------------------------
mkdir -p "$R/ros2/drone_coverage_ros" "$R/ros2/drone_whiteboard_ws/src"
cp -r "$ROS/." "$R/ros2/drone_coverage_ros/"
cp -r "$WB/." "$R/ros2/drone_whiteboard_ws/src/"
rm -rf "$R/ros2/drone_coverage_ros/build" "$R/ros2/drone_coverage_ros/install" "$R/ros2/drone_coverage_ros/log"
find "$R/ros2" "$R/Drone_Navigation-main" -name __pycache__ -type d -prune -exec rm -rf {} +

# ---- README, licence, docs from the kit -------------------------------------
cp "$T/LICENSE" "$R/LICENSE"
if [[ -f "$KIT/README.md" ]];  then cp "$KIT/README.md" "$R/README.md"; fi
if [[ -f "$KIT/.gitignore" ]]; then cp "$KIT/.gitignore" "$R/.gitignore"; fi
if [[ -d "$KIT/docs" ]];       then cp -r "$KIT/docs/." "$R/docs/"; fi

# ---- Stage 8 ---------------------------------------------------------------
STAGE8_FILES=("$R/Drone_Navigation-main/src/sensor_drone_env.py" "$R/Drone_Navigation-main/train_sensor_ppo.py"
              "$R/Drone_Navigation-main/test_sensor_env.py" "$R/Drone_Navigation-main/evaluate_final.py"
              "$R/Drone_Navigation-main/visualize_sensors.py"
              "$R/ros2/drone_coverage_ros/nodes/ppo_sensor_inference_node.py")
if [[ "$MODE" == "stage7" ]]; then
  rm -f "${STAGE8_FILES[@]}"
  rm -rf "$R/Drone_Navigation-main/models/sensor_ppo" "$R/Drone_Navigation-main/models/sensor_ppo_scratch" "$R/results/stage8"
  echo "Stage 7 baseline synced (Stage 8 files left out)."
else
  S="$T/models/sensor_ppo"
  if [[ -d "$S/best_model" ]]; then
    mkdir -p "$R/Drone_Navigation-main/models/sensor_ppo/best_model" "$R/results/stage8"
    cp "$S"/best_model/* "$R/Drone_Navigation-main/models/sensor_ppo/best_model/"
    for f in evaluations.npz train_episodes.csv sensor_ppo_final.zip sensor_ppo_vecnorm_final.pkl; do
      if [[ -f "$S/$f" ]]; then cp "$S/$f" "$R/Drone_Navigation-main/models/sensor_ppo/"; fi
    done
  fi
  SS="$T/models/sensor_ppo_scratch"
  if [[ -d "$SS/best_model" ]]; then          # first Stage 8 attempt (trained from zero), kept for the record
    mkdir -p "$R/Drone_Navigation-main/models/sensor_ppo_scratch/best_model"
    cp "$SS"/best_model/* "$R/Drone_Navigation-main/models/sensor_ppo_scratch/best_model/"
    for f in evaluations.npz train_episodes.csv; do
      if [[ -f "$SS/$f" ]]; then cp "$SS/$f" "$R/Drone_Navigation-main/models/sensor_ppo_scratch/"; fi
    done
  fi
  if [[ -d "$T/results" ]]; then cp -r "$T/results/." "$R/results/"; fi
  if [[ -d "$T/logs" ]]; then mkdir -p "$R/results/stage8/logs"; cp "$T"/logs/*.log "$R/results/stage8/logs/" 2>/dev/null || true; fi
  for f in "$T"/models/*sensor*.mp4 "$T"/models/*sensor*.gif; do
    if [[ -f "$f" ]]; then cp "$f" "$R/media/"; fi
  done
  echo "Everything synced (including Stage 8)."
fi

# ---- safety checks -----------------------------------------------------------
BIG=$(find "$R" -path "$R/.git" -prune -o -type f -size +95M -print)
if [[ -n "$BIG" ]]; then echo "WARNING: files over 95 MB (GitHub limit is 100 MB):"; echo "$BIG"; fi
echo; du -sh --exclude=.git "$R"
