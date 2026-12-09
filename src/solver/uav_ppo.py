"""Train the fixed-size SB3 PPO baseline and select by validation mean user rate."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from ..uav.env import RewardMetric, Scenario, UavDownlinkEnv
from ..uav.evaluation import TRAIN_LAYOUTS, VALID_LAYOUTS, Controller, evaluate

DEFAULT_HIDDEN = (64, 64)


def ppo_controller(model: PPO) -> Controller:
    def greedy(envs: list[UavDownlinkEnv], obs: np.ndarray) -> np.ndarray:
        return model.predict(obs, deterministic=True)[0]
    return greedy


def train(run: Path, scenario: Scenario, *, seed: int, updates: int, envs: int,
          validate_every: int, device: str = "cpu", hidden: Sequence[int] = DEFAULT_HIDDEN,
          spec_reward: str = RewardMetric.MEAN_USER) -> dict:
    rollout = envs * scenario.decisions
    if min(updates, envs, validate_every) < 1 or rollout < 2 or seed < 0:
        raise ValueError("use a nonnegative seed, positive budgets and at least two rollout steps")
    if not hidden or any(type(width) is not int or width <= 0 for width in hidden):
        raise ValueError("hidden layers need positive integer widths")
    reward_metric = RewardMetric(spec_reward)
    run.mkdir(parents=True, exist_ok=False)

    def make_env() -> UavDownlinkEnv:
        return UavDownlinkEnv(scenario, TRAIN_LAYOUTS, reward_metric=reward_metric)

    vec = DummyVecEnv([make_env] * envs)
    params = {"n_steps": scenario.decisions, "batch_size": min(128, rollout), "n_epochs": 6,
              "learning_rate": 3e-4, "gamma": 1.0, "gae_lambda": 0.95, "clip_range": 0.2,
              "ent_coef": 0.01,
              "policy_kwargs": {"net_arch": {"pi": list(hidden), "vf": list(hidden)}}}
    best_value = -float("inf")
    best_iteration = 0
    try:
        model = PPO("MlpPolicy", vec, seed=seed, device=device, **params)
        completed = 0
        with TemporaryDirectory(dir=run) as temp:
            candidate = Path(temp) / "candidate.zip"
            while completed < updates:
                block = min(validate_every, updates - completed)
                model.learn(total_timesteps=block * rollout, reset_num_timesteps=False)
                completed += block
                val = evaluate(scenario, VALID_LAYOUTS, ppo_controller(model))["mean"]
                score = val[reward_metric.value]
                if score > best_value:
                    best_value, best_iteration = score, completed
                    model.save(candidate)
                    candidate.replace(run / "best.zip")
                print(f"update {completed}/{updates}, validation {score:.3f} Mbit/s", flush=True)
    finally:
        vec.close()
    record = {"environment": asdict(scenario), "reward_metric": reward_metric.value,
              "seed": seed, "episodes": updates * envs, "steps": updates * rollout,
              "selected_iteration": best_iteration, "validation_mean_user_mbps": best_value}
    (run / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record
