"""Compare the PPO and one-shot LLM policies on identical satellite passes."""

from pathlib import Path

import torch

from ..llm.policy import load_policy
from ..scenarios import ScenarioConfig
from ..solver.ppo import DirichletPPO
from .env import EnvConfig
from .evaluate import evaluate, load_split, load_traces, split_traces


def load_ppo(path: Path, config: EnvConfig, device: str, dimensions: tuple[int, int], split: dict):
    path = path / "policy.pt" if path.is_dir() else path
    ck = torch.load(path, map_location=device, weights_only=True)
    if (
        ck["config"] != config.model_dump(mode="json")
        or ck["pt_watt"] != config.pt_watt
        or (ck["obs_dim"], ck["n_streams"]) != dimensions
    ):
        raise ValueError("PPO physical configuration or observation/action layout differs")
    if ck.get("split_seeds") is not None and ck["split_seeds"] != split:
        raise ValueError("PPO training split differs from the requested evaluation")
    model = DirichletPPO(
        *dimensions,
        ck["pt_watt"],
        hidden=len(ck["actor"]["0.bias"]),
        device=device,
    )
    model.actor.load_state_dict(ck["actor"])
    return model


def compare(scene: ScenarioConfig, runs: dict[str, Path], part: str, device: str) -> dict:
    config = scene.satellite()
    split = load_split(scene.pool)
    traces = split_traces(load_traces(scene.pool), split)[part]
    users = traces[0].k_users
    dims = (users * (users + 1) + 3 * config.geometry_features, users + 1)
    split_seeds = {name: sorted(seeds) for name, seeds in split.items()}
    policies = {
        name: (load_ppo(path, config, device, dims, split_seeds) if name == "ppo"
               else load_policy(scene, path, device))
        for name, path in runs.items()
    }
    scores = evaluate(traces, config, policies=policies, device=device, seed=0)
    return {"scenario": "satellite", "split": part, "seeds": split[part],
            "unit": "bit/s/Hz", "primary_metric": "mean_rate", "policies": scores}
