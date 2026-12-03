"""
train_sensor_ppo.py  --  Stage 8: train PPO WITH on-board sensor inputs
======================================================================
Same algorithm and parallel setup as train_multi_drone_ppo_fast.py (Stage 7),
on SensorDroneCoverageEnv (LiDAR 8 sectors + ultrasonic + IMU accel per
drone, LiDAR-triggered safety override, proximity penalty).

Everything is saved under models/sensor_ppo/ -- the Stage 7 models
(best_model_multi/, checkpoints_multi/, ppo_multi_drone_final.zip,
multi_drone_vecnorm.pkl) and dataset/static_obstacles.npy are never written.

Changes vs Stage 7 training (documented, deliberate):
  * ent_coef 0.01 -> 0.0 and log_std_init -0.5: Stage 7 showed entropy
    runaway (action std 1.25 -> 12.8). With actions clipped to [-1, 1] a
    positive entropy bonus lets the std grow for free; removing it fixes that.
  * VecNormalize statistics are saved TOGETHER with every best model and
    checkpoint, so a model is never paired with the wrong statistics.

Usage:
    python train_sensor_ppo.py --init-from-stage7 --timesteps 3000000 --n-envs 8   # warm start (recommended)
    python train_sensor_ppo.py --benchmark --n-envs 8      # ~1-2 min speed test
    python train_sensor_ppo.py --timesteps 3000000 --n-envs 8
    python train_sensor_ppo.py --timesteps 3000000 --n-envs 8 --resume
Stop any time with Ctrl+C -- the best model so far is already on disk.

Warm start (--init-from-stage7): the Stage 8 network starts as an exact copy of
the Stage 7 policy (2.38M). The first layer is widened from 84 to 156 inputs;
the 14 original inputs of each drone keep their Stage 7 weights and the 12 new
sensor inputs start at weight 0, so on step 0 the new policy acts exactly like
Stage 7. Fine-tuning then learns how much to use the sensors. VecNormalize
statistics are carried over the same way (sensor inputs: estimated from a
short rollout). Fine-tuning uses a lower learning rate (1e-4) and target_kl
0.02 (PPO stops an update early if the policy would move too far).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from sensor_drone_env import SensorDroneCoverageEnv  # noqa: E402

OUT = os.path.join(ROOT, "models", "sensor_ppo")
BEST_DIR = os.path.join(OUT, "best_model")
CKPT_DIR = os.path.join(OUT, "checkpoints")
FINAL = os.path.join(OUT, "sensor_ppo_final")
VECNORM_FINAL = os.path.join(OUT, "sensor_ppo_vecnorm_final.pkl")

PPO_PARAMS = dict(
    learning_rate=2.5e-4, n_steps=512, batch_size=128, n_epochs=10,
    gamma=0.995, gae_lambda=0.95, clip_range=0.2,
    ent_coef=0.0,                                  # was 0.01 (entropy runaway)
    policy_kwargs=dict(log_std_init=-0.5),
    verbose=1,
)
ENV_KW = dict(sensor_obs=True, safety_mode="lidar", prox_weight=0.3)


def make_env(seed, randomize_static=True):
    def _f():
        np.random.seed(seed)
        env = Monitor(SensorDroneCoverageEnv(n_drones=6, randomize_static=randomize_static, **ENV_KW),
                      info_keywords=("coverage_pct", "total_collisions", "obstacle_hits",
                                     "separation_breaches", "safety_overrides"))
        env.reset(seed=seed)
        return env
    return _f


class SaveVecNormOnBest(BaseCallback):
    """Called by EvalCallback whenever a new best model is saved."""
    def __init__(self, train_env):
        super().__init__()
        self.train_env = train_env

    def _on_step(self):
        self.train_env.save(os.path.join(BEST_DIR, "vecnormalize.pkl"))
        parent = self.parent
        meta = {"timesteps": int(self.num_timesteps),
                "best_mean_reward": float(parent.best_mean_reward),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(os.path.join(BEST_DIR, "best_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[best] saved best model + matching VecNormalize at {meta['timesteps']:,} steps "
              f"(eval reward {meta['best_mean_reward']:.1f})")
        return True


class EpisodeLog(BaseCallback):
    """Write one CSV line per finished training episode (for the learning-curve chart)."""
    def __init__(self):
        super().__init__()
        self.path = os.path.join(OUT, "train_episodes.csv")

    def _on_training_start(self):
        if not os.path.exists(self.path):
            with open(self.path, "w") as f:
                f.write("timesteps,reward,length,coverage_pct,total_collisions,obstacle_hits,"
                        "separation_breaches,safety_overrides\n")

    def _on_step(self):
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if ep:
                with open(self.path, "a") as f:
                    f.write(f"{self.num_timesteps},{ep['r']:.2f},{ep['l']},{info['coverage_pct']:.3f},"
                            f"{info['total_collisions']},{info['obstacle_hits']},"
                            f"{info['separation_breaches']},{info['safety_overrides']}\n")
        return True


S7_MODEL = os.path.join(ROOT, "models", "ppo_multi_drone_final.zip")
S7_VECNORM = os.path.join(ROOT, "models", "multi_drone_vecnorm.pkl")
N_DRONES, BASE, SENS = 6, 14, 12
PER = BASE + SENS


def _new_index(i, j):
    """Position of drone i's j-th value in the 156-dim Stage 8 observation."""
    return i * PER + j


def estimate_sensor_stats(n_steps=1500, seed=7):
    """Mean/var of the 12 sensor inputs, from a short rollout with random maps."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    env = SensorDroneCoverageEnv(n_drones=N_DRONES, randomize_static=True, **ENV_KW)
    env.reset()
    feats = []
    for t in range(n_steps):
        a = np.clip(rng.normal(0, 0.6, env.action_space.shape), -1, 1)
        _, _, term, trunc, _ = env.step(a)
        feats.append(env.sensor_features())
        if term or trunc:
            env.reset()
    f = np.concatenate(feats)                       # (n_steps*6, 12)
    return f.mean(axis=0), f.var(axis=0) + 1e-4


def warm_start_from_stage7(model, train_env):
    import pickle
    import torch as th
    s7 = PPO.load(S7_MODEL, device="cpu")
    src = s7.policy.state_dict()
    dst = model.policy.state_dict()
    for k, v in src.items():
        if k in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
            w = th.zeros_like(dst[k])                   # (64, 156), sensor columns stay 0
            for i in range(N_DRONES):
                for j in range(BASE):
                    w[:, _new_index(i, j)] = v[:, i * BASE + j]
            dst[k] = w
        elif k == "log_std":
            dst[k] = th.full_like(v, -0.5)              # std 0.6 (Stage 7 had grown to ~3-5)
        else:
            assert dst[k].shape == v.shape, k
            dst[k] = v.clone()
    model.policy.load_state_dict(dst)

    v7 = pickle.load(open(S7_VECNORM, "rb"))
    mean = np.zeros(N_DRONES * PER); var = np.ones(N_DRONES * PER)
    s_mean, s_var = estimate_sensor_stats()
    for i in range(N_DRONES):
        for j in range(BASE):
            mean[_new_index(i, j)] = v7.obs_rms.mean[i * BASE + j]
            var[_new_index(i, j)] = v7.obs_rms.var[i * BASE + j]
        mean[i * PER + BASE:(i + 1) * PER] = s_mean
        var[i * PER + BASE:(i + 1) * PER] = s_var
    train_env.obs_rms.mean, train_env.obs_rms.var = mean, var
    train_env.obs_rms.count = float(v7.obs_rms.count)
    train_env.ret_rms.mean, train_env.ret_rms.var = v7.ret_rms.mean, v7.ret_rms.var
    train_env.ret_rms.count = float(v7.ret_rms.count)
    print("[warm start] Stage 7 weights copied (84 -> 156 inputs, sensor weights = 0), "
          "VecNormalize stats carried over")


def build_envs(n_envs, resume):
    train_env = SubprocVecEnv([make_env(1000 + i) for i in range(n_envs)])
    vec_path = VECNORM_FINAL if os.path.exists(VECNORM_FINAL) else None
    if resume and vec_path:
        train_env = VecNormalize.load(vec_path, train_env)
        train_env.training = True
    else:
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    eval_env = SubprocVecEnv([make_env(999, randomize_static=False)])   # fixed Gazebo map
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
    return train_env, eval_env


def benchmark(n_envs, steps=4000):
    train_env, eval_env = build_envs(n_envs, False)
    model = PPO("MlpPolicy", train_env, **{**PPO_PARAMS, "verbose": 0})
    t0 = time.time()
    model.learn(steps)
    fps = steps / (time.time() - t0)
    print(f"\n[BENCHMARK] {fps:.0f} steps/sec with {n_envs} envs")
    for h in (1, 2, 2.5, 3):
        print(f"   {h:>4} h -> ~{int(fps * h * 3600):,} timesteps")
    train_env.close(); eval_env.close()


def train(total, n_envs, resume, init_s7=False, lr=None, target_kl=None):
    for d in (OUT, BEST_DIR, CKPT_DIR):
        os.makedirs(d, exist_ok=True)
    train_env, eval_env = build_envs(n_envs, resume)

    ckpt = CheckpointCallback(save_freq=max(100_000 // n_envs, 500), save_path=CKPT_DIR,
                              name_prefix="sensor_ppo", save_vecnormalize=True)
    evalcb = EvalCallback(eval_env, best_model_save_path=BEST_DIR, log_path=OUT,
                          eval_freq=max(50_000 // n_envs, 1000), n_eval_episodes=1,
                          deterministic=True, callback_on_new_best=SaveVecNormOnBest(train_env))
    if resume and os.path.exists(FINAL + ".zip"):
        model = PPO.load(FINAL, env=train_env, device="cpu")
        # keep the best score from before the interruption
        bi = os.path.join(BEST_DIR, "best_info.json")
        if os.path.exists(bi):
            evalcb.best_mean_reward = json.load(open(bi))["best_mean_reward"]
    else:
        params = dict(PPO_PARAMS)
        if lr is not None:
            params["learning_rate"] = lr
        if target_kl is not None:
            params["target_kl"] = target_kl      # stop an update early if the policy moves too far
        model = PPO("MlpPolicy", train_env, device="cpu", **params)
        if init_s7:
            warm_start_from_stage7(model, train_env)

    print(f"\n=== Sensor-PPO training: {total:,} steps, {n_envs} envs, obs {train_env.observation_space.shape} ===")
    print(f"=== Output: {OUT} ===\n")
    t0 = time.time()
    try:
        model.learn(total_timesteps=total, callback=[ckpt, evalcb, EpisodeLog()],
                    reset_num_timesteps=not resume, progress_bar=True)
    except KeyboardInterrupt:
        print("\n[stop] Ctrl+C received -- saving current model before exit ...")
    model.save(FINAL)
    train_env.save(VECNORM_FINAL)
    print(f"[done] {(time.time() - t0) / 60:.1f} min. Final -> {FINAL}.zip ; best -> {BEST_DIR}/best_model.zip")
    for e in (train_env, eval_env):
        try:
            e.close()
        except Exception:
            pass   # workers already stopped by Ctrl+C -- models are saved above


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--init-from-stage7", action="store_true", help="warm start from the Stage 7 policy")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default 2.5e-4; warm start uses 1e-4)")
    ap.add_argument("--target-kl", type=float, default=None, help="PPO target KL (warm start uses 0.02)")
    a = ap.parse_args()
    lr = a.lr if a.lr is not None else (1e-4 if a.init_from_stage7 else None)
    tkl = a.target_kl if a.target_kl is not None else (0.02 if a.init_from_stage7 else None)
    if a.benchmark:
        benchmark(a.n_envs)
    else:
        train(a.timesteps, a.n_envs, a.resume, init_s7=a.init_from_stage7, lr=lr, target_kl=tkl)
