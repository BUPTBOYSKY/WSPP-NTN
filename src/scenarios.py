"""Read the active scenario and resolve file locations relative to the project."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from .satellite.env import EnvConfig
    from .uav.env import Scenario

ROOT = Path(__file__).resolve().parents[1]
SATELLITE_CONFIG = "config/satellite.yaml"
UAV_CONFIG = "config/uav.yaml"


def project_path(path: str | Path) -> Path:
    return (ROOT / path).resolve()


def relative_path(path: str | Path) -> str:
    return os.path.relpath(project_path(path), ROOT)


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class ScenarioConfig:
    kind: str
    environment: dict
    ppo: dict
    llm: dict
    traces_dir: str | None = None
    generation: dict | None = None

    def satellite(self) -> EnvConfig:
        from .satellite.env import EnvConfig

        if self.kind != "satellite":
            raise ValueError("select a satellite scenario")
        return EnvConfig(**self.environment)

    def uav(self, num_users: int | None = None) -> Scenario:
        from .uav.env import Scenario

        if self.kind != "uav":
            raise ValueError("select a UAV scenario")
        params = self.environment if num_users is None else {**self.environment, "users": num_users}
        return Scenario(**params)

    @property
    def pool(self) -> Path:
        if not self.traces_dir:
            raise ValueError("the satellite scenario requires traces_dir")
        return project_path(self.traces_dir)


def load_config(path: str | Path = SATELLITE_CONFIG) -> ScenarioConfig:
    data = yaml.safe_load(project_path(path).read_text())
    if not isinstance(data, dict) or data.get("kind") not in ("satellite", "uav"):
        raise ValueError("scenario YAML must specify kind: satellite or uav")
    for key in ("environment", "ppo", "llm"):
        if not isinstance(data.get(key), dict):
            raise ValueError(f"{path} requires a {key} mapping")
    if data["kind"] == "uav":
        ppo = data["ppo"]
        for key in ("reward_metric", "spec_reward"):
            if key in ppo and ppo[key] != "mean_user_mbps":
                raise ValueError(f"UAV ppo.{key} must be mean_user_mbps")
        ppo.pop("spec_reward", None)
        ppo["reward_metric"] = "mean_user_mbps"
    env = data["environment"]
    if data["kind"] == "uav" and "num_users" in env:
        if "users" in env:
            raise ValueError("specify only num_users or its legacy alias users")
        env["users"] = env.pop("num_users")
    try:
        return ScenarioConfig(**data)
    except TypeError as exc:
        raise ValueError(f"invalid scenario fields in {path}: {exc}") from None
