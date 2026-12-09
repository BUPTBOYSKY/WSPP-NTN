"""Compare the PPO and one-shot LLM actors on the same UAV layouts."""

from dataclasses import asdict
from pathlib import Path

from stable_baselines3 import PPO

from ..llm.policy import load_policy
from ..scenarios import ScenarioConfig, read_json
from ..solver.uav_ppo import ppo_controller
from .evaluation import TEST_LAYOUTS, TRAIN_LAYOUTS, VALID_LAYOUTS, evaluate


def compare(scene: ScenarioConfig, runs: dict[str, Path], part: str, device: str) -> dict:
    config = scene.uav()
    seeds = {"train": TRAIN_LAYOUTS, "val": VALID_LAYOUTS, "test": TEST_LAYOUTS}[part]
    scores = {}
    for name, path in runs.items():
        if name == "ppo":
            file = path / "best.zip" if path.is_dir() else path
            record = read_json(file.parent / "run.json")
            if (record["environment"] != asdict(config)
                    or record["reward_metric"] != "mean_user_mbps"):
                raise ValueError("PPO checkpoint and UAV evaluation task differ")
            controller = ppo_controller(PPO.load(file, device=device))
        else:
            controller = load_policy(scene, path)
        scores[name] = evaluate(config, seeds, controller)["mean"]
    return {"scenario": "uav", "split": part, "seeds": list(seeds),
            "unit": "Mbit/s", "primary_metric": "mean_user_mbps", "policies": scores}
