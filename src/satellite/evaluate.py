"""Score satellite policies on the same channel traces and frozen precoders."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from ..solver.base import BaseSolver
from .core import DifferentiableRSMACore
from .env import BatchedRSMAEnv, EnvConfig
from .schema import Trace

__all__ = ["evaluate", "load_split", "load_traces", "split_traces"]


def load_traces(traces_dir: str | Path) -> list[Trace]:
    paths = sorted(Path(traces_dir).glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"no traces under {traces_dir}")
    return [Trace.load(p) for p in paths]


def load_split(traces_dir: str | Path) -> dict[str, tuple[int, ...]]:
    """Read the seed split saved by the LoS generator."""
    manifest = json.loads((Path(traces_dir) / "manifest.json").read_bytes())
    return {name: tuple(seeds) for name, seeds in manifest["split"].items()}


def split_traces(
    traces: Sequence[Trace], split: dict[str, Sequence[int]]
) -> dict[str, list[Trace]]:
    """Assign each pass to its declared split by drop seed."""
    assignment = {}
    for name, seeds in split.items():
        for seed in seeds:
            if seed in assignment:
                raise ValueError(f"seed {seed} appears more than once in split {split}")
            assignment[seed] = name
    out = {name: [] for name in split}
    for trace in traces:
        if "seed" not in trace.meta:
            raise ValueError("trace is missing its drop seed")
        seed = int(trace.meta["seed"])
        if seed not in assignment:
            raise ValueError(f"seed {seed} is not assigned to a split; update {split}")
        out[assignment[seed]].append(trace)
    empty = [name for name, part in out.items() if not part]
    if empty:
        raise ValueError(f"split parts {empty} are empty; check pool seeds {split}")
    return out


def _score(core: DifferentiableRSMACore, q: Tensor, power: Tensor) -> dict[str, float]:
    out = core.forward(q, power)
    return {
        "mean_rate": float(out.reward.mean()),
        "raw_sum_rate": float(out.rate_user.sum(-1).mean()),
        "violation": float(out.violation.mean()),
    }


@torch.no_grad()
def evaluate(
    traces: Sequence[Trace], config: EnvConfig, *, policies: dict[str, BaseSolver],
    device: str = "cpu", seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Average each policy's strict scores within a pass and then across passes."""
    if not traces:
        raise ValueError("need at least one trace")
    core = DifferentiableRSMACore(pt_watt=config.pt_watt, sigma2_watt=config.sigma2_watt,
                                  c_th=config.c_th)
    per = {name: [] for name in policies}
    for trace in traces:
        env = BatchedRSMAEnv([trace], config, batch=1, device=device, seed=seed)
        env.reset(seed=seed)
        obs = env.observations()[:, 0]
        for name, policy in policies.items():
            per[name].append(_score(core, env.q[0], policy.act(obs)))

    results: dict[str, dict[str, float]] = {}
    for name, passes in per.items():
        rates = torch.tensor([p["mean_rate"] for p in passes])
        results[name] = {
            "mean_rate": float(rates.mean()),
            "raw_sum_rate": sum(p["raw_sum_rate"] for p in passes) / len(passes),
            "p5_pass_rate": float(torch.quantile(rates, 0.05)),
            "violation": float(torch.tensor([p["violation"] for p in passes]).mean()),
        }
    return results
