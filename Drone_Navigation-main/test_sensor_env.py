"""
test_sensor_env.py -- checks for the Stage 8 sensor environment.

  1. Equivalence: with sensors off + oracle safety + no proximity penalty,
     SensorDroneCoverageEnv reproduces MultiDroneCoverageEnv step-for-step
     (same positions, rewards, collisions) under the same random seed.
  2. Sensor mode: observation is 156-dim, finite, LiDAR within 0.15-12 m.
  3. Random training maps never touch dataset/static_obstacles.npy.

Run:  python test_sensor_env.py
"""
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import builtins
_print = builtins.print
from multi_drone_coverage_env import MultiDroneCoverageEnv  # noqa: E402
from sensor_drone_env import SensorDroneCoverageEnv          # noqa: E402

STEPS = int(os.environ.get("TEST_STEPS", 300))
MAP = os.path.join(HERE, "dataset", "static_obstacles.npy")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def run(env_cls, seed, **kw):
    np.random.seed(seed)
    builtins.print = lambda *a, **k: None
    try:
        env = env_cls(n_drones=6, **kw)
        env.reset()
        rng = np.random.default_rng(seed)       # actions from a separate stream
        traj = []
        for _ in range(STEPS):
            a = rng.uniform(-1, 1, env.action_space.shape)
            obs, r, term, trunc, info = env.step(a)
            traj.append((env.positions.copy(), r, info["total_collisions"], obs[:84].copy()))
            if term or trunc:
                break
    finally:
        builtins.print = _print
    return env, traj, info


def test_equivalence():
    for seed in (0, 1):
        _, a, ia = run(MultiDroneCoverageEnv, seed)
        e, b, ib = run(SensorDroneCoverageEnv, seed, sensor_obs=False,
                       safety_mode="oracle", prox_weight=0.0)
        assert len(a) == len(b)
        for t, (x, y) in enumerate(zip(a, b)):
            assert np.allclose(x[0], y[0]), f"positions differ at step {t}"
            assert abs(x[1] - y[1]) < 1e-9, f"reward differs at step {t}"
            assert x[2] == y[2], f"collisions differ at step {t}"
            assert np.allclose(x[3], y[3]), f"observation differs at step {t}"
        assert ib["obstacle_hits"] + ib["separation_breaches"] == ib["total_collisions"]
        print(f"[PASS] equivalence seed={seed}: {len(a)} steps identical | "
              f"coverage {ia['coverage_pct']:.1f}% | collisions {ia['total_collisions']} "
              f"(obstacle {ib['obstacle_hits']}, separation {ib['separation_breaches']}, "
              f"overrides {ib['safety_overrides']})")


def test_sensor_mode():
    before = md5(MAP)
    env, traj, info = run(SensorDroneCoverageEnv, 3, sensor_obs=True,
                          safety_mode="lidar", randomize_static=True)
    obs = env._get_obs()
    assert obs.shape == (156,), obs.shape
    assert env.observation_space.shape == (156,)
    assert np.all(np.isfinite(obs))
    assert env.lidar.min() >= 0.15 - 1e-9 and env.lidar.max() <= 12.0 + 1e-9
    assert np.all((env.ultra >= 0.02) & (env.ultra <= 4.0))
    assert md5(MAP) == before, "dataset/static_obstacles.npy was modified!"
    env.reset(); env.reset()
    assert md5(MAP) == before, "dataset/static_obstacles.npy was modified on reset!"
    print(f"[PASS] sensor mode: obs 156-dim, LiDAR {env.lidar.min():.2f}-{env.lidar.max():.2f} m, "
          f"coverage {info['coverage_pct']:.1f}% | obstacle hits {info['obstacle_hits']}, "
          f"overrides {info['safety_overrides']}")
    print("       drone1 LiDAR sectors:", np.round(env.lidar[0], 2), "| ultrasonic:", round(float(env.ultra[0]), 2))
    print("[PASS] obstacle map file untouched (md5 unchanged)")


if __name__ == "__main__":
    test_equivalence()
    test_sensor_mode()
    print("\nALL TESTS PASSED")
