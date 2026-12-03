#!/usr/bin/env python3
"""
generate_gazebo_world.py
=========================
Converts the existing NumPy-based simulation data (terrain.npy, static_obstacles.npy)
into a real Gazebo Sim world file (.sdf) with:
  - A heightmap generated from terrain.npy
  - Individual tree (cylinder trunk) and rock (sphere) models placed from static_obstacles.npy
  - 5 recharge station markers
  - 6 drone start-position markers (visual only, for reference)

Run this ON THE MACHINE that has the actual terrain.npy / static_obstacles.npy files
(i.e. wherever the original Drone_Navigation-main/dataset/ folder lives).

Usage:
    python3 generate_gazebo_world.py \\
        --dataset /path/to/Drone_Navigation-main/dataset \\
        --output  /path/to/drone_coverage_ros/worlds

Output:
    <output>/coverage_arena.sdf       -- the Gazebo world file
    <output>/heightmap.png            -- the terrain heightmap image the world references
"""

import os
import argparse
import numpy as np

try:
    from PIL import Image
except ImportError:
    raise SystemExit(
        "This script needs Pillow to write the heightmap PNG.\n"
        "Install it with: pip install Pillow --break-system-packages"
    )

# ---------------------------------------------------------------------------
# Constants (must match the values used across the Python project)
# ---------------------------------------------------------------------------
GRID_X = 100
GRID_Y = 100
MAX_TERRAIN_HEIGHT = 4.0   # matches generate_terrain.py's MAX_HEIGHT

RECHARGE_STATIONS_XY = [(20, 20), (20, 80), (50, 50), (80, 20), (80, 80)]
DRONE_STARTS_XY = [(4, 4), (4, 6), (6, 4), (6, 6), (5, 4), (5, 6)]


# ---------------------------------------------------------------------------
# Heightmap image generation
# ---------------------------------------------------------------------------
def write_heightmap_png(terrain: np.ndarray, out_path: str) -> None:
    """
    Gazebo Sim's heightmap geometry expects a grayscale image where pixel
    value maps linearly to elevation. We write a 16-bit PNG for good
    vertical resolution (terrain.npy heights are floats 0-4.0m).

    IMPORTANT: Gazebo Sim's Ogre2 renderer requires the heightmap image's
    PIXEL dimensions to be a power of two (e.g. 128, 256) -- this is a
    render-engine sampling constraint, separate from the world's actual
    physical size in meters (which is set independently via the <size>
    tag in the world SDF and is unaffected by this resize). terrain.npy
    is 100x100, which is NOT a power of two, so we resample it to 128x128
    pixels here purely for Gazebo's benefit.
    """
    try:
        from scipy.ndimage import zoom
    except ImportError:
        raise SystemExit(
            "This script needs scipy to resample the heightmap to a "
            "power-of-two size.\nInstall it with: pip install scipy --break-system-packages"
        )

    target_size = 128  # nearest power-of-two >= 100
    zoom_factor = target_size / terrain.shape[0]
    resized = zoom(terrain, zoom_factor, order=1)  # bilinear, preserves elevation shape

    normalized = (resized / MAX_TERRAIN_HEIGHT * 65535.0).clip(0, 65535).astype(np.uint16)
    img = Image.fromarray(normalized, mode="I;16")
    img.save(out_path)
    print(f"[heightmap] Saved {out_path}  ({normalized.shape[0]}x{normalized.shape[1]} px, "
          f"resampled from {terrain.shape[0]}x{terrain.shape[1]} for Gazebo's power-of-two requirement)")
    print(f"[heightmap] Elevation range preserved: {terrain.min():.2f}m - {terrain.max():.2f}m")


# ---------------------------------------------------------------------------
# Static obstacle -> SDF model conversion
# ---------------------------------------------------------------------------
def obstacles_to_sdf_models(static: np.ndarray, terrain: np.ndarray) -> str:
    """
    Converts the 3D boolean static_obstacles.npy grid into simplified SDF
    <model> entries: a cylinder trunk + sphere canopy per tree, a single
    sphere per rock cluster centroid. This is a deliberate simplification
    versus the original per-cell voxel representation (hundreds of
    individual full-resolution voxels would be far too many Gazebo entities
    to simulate at reasonable frame rate) — one drone-visible obstacle
    object per tree/rock is enough for LiDAR/camera to detect it correctly.
    """
    tx, ty, tz = static.shape
    models = []
    tree_id = 0
    rock_id = 0

    visited = np.zeros((tx, ty), dtype=bool)

    for x in range(tx):
        for y in range(ty):
            if visited[x, y]:
                continue
            blocked_zs = np.where(static[x, y])[0]
            if len(blocked_zs) == 0:
                continue

            z_min = int(blocked_zs.min())
            z_max = int(blocked_zs.max())
            height = z_max - z_min + 1
            ground_z = float(terrain[x, y])
            cx, cy = x + 0.5, y + 0.5

            if height >= 5:
                # Tree: cylinder trunk + sphere canopy
                trunk_h = height * 0.6
                canopy_r = 1.2
                models.append(f'''
    <model name="tree_{tree_id}">
      <static>true</static>
      <pose>{cx} {cy} {ground_z} 0 0 0</pose>
      <link name="trunk">
        <visual name="trunk_vis">
          <pose>0 0 {trunk_h/2} 0 0 0</pose>
          <geometry><cylinder><radius>0.25</radius><length>{trunk_h}</length></cylinder></geometry>
          <material><ambient>0.36 0.25 0.16 1</ambient><diffuse>0.36 0.25 0.16 1</diffuse></material>
        </visual>
        <collision name="trunk_col">
          <pose>0 0 {trunk_h/2} 0 0 0</pose>
          <geometry><cylinder><radius>0.25</radius><length>{trunk_h}</length></cylinder></geometry>
        </collision>
        <visual name="canopy_vis">
          <pose>0 0 {trunk_h + canopy_r*0.6} 0 0 0</pose>
          <geometry><sphere><radius>{canopy_r}</radius></sphere></geometry>
          <material><ambient>0.18 0.55 0.34 1</ambient><diffuse>0.18 0.55 0.34 1</diffuse></material>
        </visual>
        <collision name="canopy_col">
          <pose>0 0 {trunk_h + canopy_r*0.6} 0 0 0</pose>
          <geometry><sphere><radius>{canopy_r}</radius></sphere></geometry>
        </collision>
      </link>
    </model>''')
                tree_id += 1
                visited[x, y] = True
            else:
                # Rock: single sphere at cluster centroid, mark a small
                # neighborhood as visited so we don't spam one model per cell
                rock_h = max(height, 1)
                models.append(f'''
    <model name="rock_{rock_id}">
      <static>true</static>
      <pose>{cx} {cy} {ground_z + rock_h/2} 0 0 0</pose>
      <link name="rock_link">
        <visual name="rock_vis">
          <geometry><sphere><radius>{max(1.0, rock_h/2)}</radius></sphere></geometry>
          <material><ambient>0.41 0.41 0.41 1</ambient><diffuse>0.41 0.41 0.41 1</diffuse></material>
        </visual>
        <collision name="rock_col">
          <geometry><sphere><radius>{max(1.0, rock_h/2)}</radius></sphere></geometry>
        </collision>
      </link>
    </model>''')
                rock_id += 1
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < tx and 0 <= ny < ty:
                            visited[nx, ny] = True

    print(f"[obstacles] Placed {tree_id} tree models, {rock_id} rock models")
    return "".join(models)


def markers_to_sdf(positions_xy, terrain, prefix, color) -> str:
    """Flat colored disc markers for recharge stations / drone starts (visual reference only)."""
    out = []
    for i, (x, y) in enumerate(positions_xy):
        z = float(terrain[int(x), int(y)]) + 0.05
        out.append(f'''
    <model name="{prefix}_{i}">
      <static>true</static>
      <pose>{x} {y} {z} 0 0 0</pose>
      <link name="marker">
        <visual name="vis">
          <geometry><cylinder><radius>1.5</radius><length>0.1</length></cylinder></geometry>
          <material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material>
        </visual>
      </link>
    </model>''')
    return "".join(out)


# ---------------------------------------------------------------------------
# World SDF assembly
# ---------------------------------------------------------------------------
WORLD_TEMPLATE = """<?xml version="1.0" ?>
<sdf version="1.8">
  <world name="coverage_arena">
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"></plugin>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"></plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"></plugin>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"></plugin>

    <scene><ambient>0.7 0.7 0.7 1.0</ambient><shadows>true</shadows></scene>
    <light type="directional" name="sun">
      <pose>0 0 30 0 0 0</pose>
      <diffuse>1 1 1 1</diffuse>
      <direction>-0.4 0.2 -0.9</direction>
    </light>

    <model name="terrain">
      <static>true</static>
      <link name="terrain_link">
        <collision name="terrain_col">
          <geometry>
            <heightmap>
              <uri>file://{heightmap_path}</uri>
              <size>{grid_x} {grid_y} {max_height}</size>
              <pos>0 0 0</pos>
            </heightmap>
          </geometry>
        </collision>
      </link>
    </model>

    <!--
      NOTE: The heightmap's own <visual> is intentionally omitted here.
      Ogre2's heightmap terrain shader fails to compile in this environment
      (both hardware and software GL rendering), likely a WSLg/Mesa
      limitation with this specific advanced shader. The COLLISION geometry
      above is the real heightmap and is what LiDAR raycasts against and
      what the physics engine uses for drone/ground contact -- this is
      unaffected by the shader issue. Below is a flat, uncontoured ground
      plane purely so there's something visible in the GUI; drones will
      still correctly detect and collide with the real terrain elevation,
      they'll just visually appear to fly "through" a flat green floor
      rather than over visible hills. This is a cosmetic-only tradeoff.
    -->
    <model name="terrain_visual_flat">
      <static>true</static>
      <link name="flat_ground_link">
        <visual name="flat_ground_vis">
          <pose>0 0 0.05 0 0 0</pose>
          <geometry><plane><normal>0 0 1</normal><size>{grid_x} {grid_y}</size></plane></geometry>
          <material><ambient>0.3 0.5 0.25 1</ambient><diffuse>0.3 0.5 0.25 1</diffuse></material>
        </visual>
      </link>
    </model>

{obstacle_models}
{recharge_markers}
{start_markers}

  </world>
</sdf>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Path to the dataset/ folder containing terrain.npy and static_obstacles.npy")
    parser.add_argument("--output", required=True, help="Output directory for the generated world files")
    args = parser.parse_args()

    terrain_path = os.path.join(args.dataset, "terrain.npy")
    static_path = os.path.join(args.dataset, "static_obstacles.npy")

    if not os.path.exists(terrain_path):
        raise SystemExit(f"terrain.npy not found at {terrain_path}")
    if not os.path.exists(static_path):
        raise SystemExit(f"static_obstacles.npy not found at {static_path}")

    terrain = np.load(terrain_path)
    static = np.load(static_path)

    os.makedirs(args.output, exist_ok=True)
    heightmap_path = os.path.join(args.output, "heightmap.png")
    write_heightmap_png(terrain, heightmap_path)

    obstacle_models = obstacles_to_sdf_models(static, terrain)
    recharge_markers = markers_to_sdf(RECHARGE_STATIONS_XY, terrain, "recharge_station", "1.0 0.0 1.0")
    start_markers = markers_to_sdf(DRONE_STARTS_XY, terrain, "drone_start", "0.0 1.0 1.0")

    world_sdf = WORLD_TEMPLATE.format(
        heightmap_path=os.path.abspath(heightmap_path),
        grid_x=GRID_X,
        grid_y=GRID_Y,
        max_height=MAX_TERRAIN_HEIGHT,
        obstacle_models=obstacle_models,
        recharge_markers=recharge_markers,
        start_markers=start_markers,
    )

    world_out = os.path.join(args.output, "coverage_arena.sdf")
    with open(world_out, "w") as f:
        f.write(world_sdf)
    print(f"\n[world] Saved -> {world_out}")
    print("\nNOTE: If Gazebo fails to load the heightmap with a size/format error,")
    print("this is the same class of issue as the hoop.obj path problem from the")
    print("PX4 project earlier -- check the <uri> path is correct for THIS machine,")
    print("and confirm Gazebo Sim's Ogre2 heightmap component doesn't reject 100x100")
    print("(older Gazebo Classic required 2^n+1 sizes; Gazebo Sim does not, but if")
    print("you hit an error here, resizing to 101x101 via np.pad is the fallback fix.)")


if __name__ == "__main__":
    main()