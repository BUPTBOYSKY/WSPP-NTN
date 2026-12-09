"""Freeze and reload a model's numerical response for the two demo environments."""

import json
from pathlib import Path

from ..scenarios import ScenarioConfig


def build_policy(scene: ScenarioConfig, reply: str, device: str = "cpu"):
    hidden = scene.ppo["hidden"]
    if scene.kind == "satellite":
        from .api_mlp import policy_from_reply

        return policy_from_reply(reply, scene.satellite(), hidden).to(device)
    from .uav_actor import actor_controller, parse_actor

    config = scene.uav()
    _, tensors = parse_actor(reply, config, hidden)
    return actor_controller(config, tensors)


def load_policy(scene: ScenarioConfig, path: Path, device: str = "cpu"):
    file = path / "policy.json" if path.is_dir() else path
    record = json.loads(file.read_bytes())
    if (record["scenario"] != scene.kind or record["environment"] != scene.environment
            or record["hidden"] != scene.ppo["hidden"]):
        raise ValueError("LLM policy and evaluation configuration differ")
    return build_policy(scene, record["reply"], device)
