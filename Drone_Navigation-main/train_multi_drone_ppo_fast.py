"""
train_multi_drone_ppo_fast.py
==============================
Parallelized version of train_multi_drone_ppo.py for CPU-only, time-boxed
training. Same PPO algorithm, same MultiDroneCoverageEnv, same reward
structure -- the only change is using SubprocVecEnv with N parallel worker
processes instead of a single DummyVecEnv, so environment steps are
collected in parallel across your CPU cores.

Usage:
    # Step 1: benchmark real steps/sec on this machine (takes ~1-2 min)
    python train_multi_drone_ppo_fast.py --benchmark --n-envs 8

    # Step 2: run the real training for your time budget
    python train_multi_drone_ppo_fast.py --timesteps 200000 --n-envs 8

    # Resume if interrupted
    python train_multi_drone_ppo_fast.py --timesteps 200000 --n-envs 8 --resume
"""

import os
import sys
import time
import argparse

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_MODULE_DIR = os.path.join(_SRC_DIR, "src")
if _SRC_MODULE_DIR not in sys.path:
    sys.path.insert(0, _SRC_MODULE_DIR)

from multi_drone_coverage_env import MultiDroneCoverageEnv  # noqa: E402

DEFAULT_TIMESTEPS: int = 200_000
SAVE_DIR: str = os.path.join(_SRC_DIR, "models")

PPO_PARAMS: dict = {
    "learning_rate": 2.5e-4,
    "n_steps": 512,       # smaller per-env n_steps since we now have many envs
    "batch_size": 128,
    "n_epochs": 10,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "verbose": 1,
}

_MODEL_FINAL_PATH = os.path.join(SAVE_DIR, "ppo_multi_drone_final")
_VECNORM_PATH = os.path.join(SAVE_DIR, "multi_drone_vecnorm.pkl")
_BEST_MODEL_DIR = os.path.join(SAVE_DIR, "best_model_multi")
_CHECKPOINT_DIR = os.path.join(SAVE_DIR, "checkpoints_multi")


def make_env_fn(n_drones: int = 6, randomize_static: bool = False, seed: int = 0):
    def _factory():
        env = MultiDroneCoverageEnv(n_drones=n_drones, randomize_static=randomize_static)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _factory


class CoverageLogCallback(BaseCallback):
    def __init__(self, log_freq: int = 1_000, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.log_freq = log_freq
        self._episode_coverage = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [{}])
        for info in infos:
            if "coverage_pct" in info:
                self._episode_coverage.append(float(info["coverage_pct"]))
        if self.num_timesteps % self.log_freq == 0 and self._episode_coverage:
            self.logger.record("train/coverage_pct", np.mean(self._episode_coverage))
            self._episode_coverage.clear()
        return True


def run_benchmark(n_envs: int, bench_steps: int = 4000):
    print(f"\n[BENCHMARK] {n_envs} parallel envs, {bench_steps} timesteps ...")
    train_env = SubprocVecEnv(
        [make_env_fn(n_drones=6, randomize_static=True, seed=i) for i in range(n_envs)]
    )
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        **PPO_PARAMS,
    )

    t0 = time.time()
    model.learn(total_timesteps=bench_steps, progress_bar=False)
    elapsed = time.time() - t0

    steps_per_sec = bench_steps / elapsed
    print(f"\n[BENCHMARK] {bench_steps} timesteps in {elapsed:.1f}s")
    print(f"[BENCHMARK] -> {steps_per_sec:.1f} steps/sec with n_envs={n_envs}")
    print(f"[BENCHMARK] Projected timesteps for common time budgets:")
    for hrs in [1, 4, 8, 12, 20]:
        proj = int(steps_per_sec * hrs * 3600)
        print(f"    {hrs:>3d} hr(s) -> ~{proj:,} timesteps")

    train_env.close()


def train(total_timesteps: int, n_envs: int, resume: bool):
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(_CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(_BEST_MODEL_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Multi-Drone PPO Training (parallelized)")
    print(f"  Total timesteps : {total_timesteps:,}")
    print(f"  Parallel envs   : {n_envs}")
    print(f"  Resume          : {resume}")
    print(f"  Save directory  : {os.path.abspath(SAVE_DIR)}")
    print(f"{'='*60}\n")

    train_env = SubprocVecEnv(
        [make_env_fn(n_drones=6, randomize_static=True, seed=i) for i in range(n_envs)]
    )

    if resume and os.path.isfile(_VECNORM_PATH):
        print(f"[Resume] Loading VecNormalize stats from: {_VECNORM_PATH}")
        train_env = VecNormalize.load(_VECNORM_PATH, train_env)
        train_env.training = True
        train_env.norm_reward = True
    else:
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = SubprocVecEnv([make_env_fn(n_drones=6, randomize_static=False, seed=999)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(100_000 // n_envs, 500),
        save_path=_CHECKPOINT_DIR,
        name_prefix="ppo_multi_drone",
        save_vecnormalize=True,
        verbose=1,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=_BEST_MODEL_DIR,
        log_path=SAVE_DIR,
        eval_freq=max(50_000 // n_envs, 1000),
        n_eval_episodes=1,
        deterministic=True,
        render=False,
        verbose=1,
    )
    coverage_log_cb = CoverageLogCallback(log_freq=1_000, verbose=0)
    callbacks = [checkpoint_cb, eval_cb, coverage_log_cb]

    model_zip = _MODEL_FINAL_PATH + ".zip"
    if resume and os.path.isfile(model_zip):
        print(f"[Resume] Loading model from: {model_zip}")
        model = PPO.load(
            _MODEL_FINAL_PATH,
            env=train_env,
            **{k: v for k, v in PPO_PARAMS.items() if k != "verbose"},
            verbose=PPO_PARAMS["verbose"],
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            **PPO_PARAMS,
        )

    print("\n[Train] Starting model.learn() ...")
    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        reset_num_timesteps=not resume,
        progress_bar=True,
    )
    elapsed = time.time() - t0
    print(f"\n[Train] Training complete in {elapsed/60:.1f} minutes.")

    model.save(_MODEL_FINAL_PATH)
    train_env.save(_VECNORM_PATH)

    print(f"[Save] Model   -> {_MODEL_FINAL_PATH}.zip")
    print(f"[Save] VecNorm -> {_VECNORM_PATH}")

    train_env.close()
    eval_env.close()
    print("\n[Done] All artefacts saved successfully.")


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--benchmark", action="store_true", default=False)
    parser.add_argument("--bench-steps", type=int, default=4000)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.benchmark:
        run_benchmark(n_envs=args.n_envs, bench_steps=args.bench_steps)
    else:
        train(total_timesteps=args.timesteps, n_envs=args.n_envs, resume=args.resume)
