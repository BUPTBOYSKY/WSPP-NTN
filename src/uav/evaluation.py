"""Score a UAV policy on fixed user layouts."""

from collections.abc import Callable, Sequence

import numpy as np

from .env import RewardMetric, Scenario, UavDownlinkEnv

TRAIN_LAYOUTS = range(256)
VALID_LAYOUTS = range(10_000, 10_016)
TEST_LAYOUTS = range(20_000, 20_032)

Controller = Callable[[list[UavDownlinkEnv], np.ndarray], np.ndarray]


def evaluate(config: Scenario, seeds: Sequence[int], controller: Controller, *,
             reward_metric: RewardMetric = RewardMetric.MEAN_USER) -> dict:
    """Average per-mission metrics equally across layouts; rates use the entire mission."""
    reward_metric = RewardMetric(reward_metric)
    envs = [UavDownlinkEnv(config, reward_metric=reward_metric) for _ in seeds]
    obs = np.stack([env.reset(seed=seed)[0] for env, seed in zip(envs, seeds, strict=True)])
    for _ in range(config.decisions):
        actions = controller(envs, obs)
        obs = np.stack([env.step(a)[0] for env, a in zip(envs, actions, strict=True)])
    records = []
    mission_slots = config.decisions * config.slots_per_decision
    for env in envs:
        rates = env.bits / (config.mission_s * 1e6)
        records.append({
            "layout_seed": env.layout_seed, "user_mbps": rates.tolist(),
            "mean_user_mbps": float(rates.mean()),
            "min_user_mbps": float(rates.min()), "sum_mbps": float(rates.sum()),
            "qos_violation_fraction": float(np.mean(rates < config.qos_mbps)),
            "radio_outage_fraction": env.outage_slots / mission_slots,
            "travel_m": env.travel_m,
        })
        env.close()
    metrics = ("mean_user_mbps", "min_user_mbps", "sum_mbps", "qos_violation_fraction",
               "radio_outage_fraction", "travel_m")
    return {"mean": {key: float(np.mean([row[key] for row in records])) for key in metrics},
            "layouts": records}
