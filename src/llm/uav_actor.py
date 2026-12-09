"""Directly authored weights for the same two-head SB3 actor used by UAV PPO."""

import json
from collections.abc import Sequence

import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from ..solver.uav_ppo import DEFAULT_HIDDEN
from ..uav.env import Scenario, UavDownlinkEnv
from ..uav.evaluation import Controller
from ..uav.spec import task_spec

PARAMETERS = {
    "W1": "mlp_extractor.policy_net.0.weight", "b1": "mlp_extractor.policy_net.0.bias",
    "W2": "mlp_extractor.policy_net.2.weight", "b2": "mlp_extractor.policy_net.2.bias",
    "W3": "action_net.weight", "b3": "action_net.bias",
}
FLOAT32_MAX = torch.finfo(torch.float32).max


def shapes(config: Scenario, hidden: Sequence[int] = DEFAULT_HIDDEN) -> dict[str, tuple[int, ...]]:
    h1, h2 = hidden
    inputs, outputs = 3 + 4 * config.users, 5 + config.users
    return {"W1": (h1, inputs), "b1": (h1,), "W2": (h2, h1), "b2": (h2,),
            "W3": (outputs, h2), "b3": (outputs,)}


def _distinct(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def parse_actor(raw: str, config: Scenario, hidden: Sequence[int] = DEFAULT_HIDDEN
                ) -> tuple[dict, dict[str, torch.Tensor]]:
    """Load one set of sparse numeric weights into a zero-initialized actor."""
    obj = json.loads(raw, object_pairs_hook=_distinct)
    if (not isinstance(obj, dict) or set(obj) != {"explanation", "weights"}
            or not isinstance(obj["explanation"], str) or not obj["explanation"].strip()
            or not isinstance(obj["weights"], dict) or set(obj["weights"]) != set(PARAMETERS)):
        raise ValueError("required keys: a nonempty explanation and weights with all six tensors")
    tensors = {}
    for key, shape in shapes(config, hidden).items():
        entries = obj["weights"][key]
        if not isinstance(entries, list):
            raise ValueError(f"{key} needs a list of coordinate entries")
        tensor = torch.zeros(shape, dtype=torch.float32)
        seen = set()
        for n, entry in enumerate(entries):
            label = f"{key}[{n}]"
            if not isinstance(entry, list) or len(entry) != len(shape) + 1:
                raise ValueError(f"{label} needs {len(shape)} indices followed by a number")
            indices, value = tuple(entry[:-1]), entry[-1]
            if any(type(i) is not int or not 0 <= i < limit
                   for i, limit in zip(indices, shape, strict=True)):
                raise ValueError(f"{label} has an invalid zero-based coordinate for shape {shape}")
            if indices in seen:
                raise ValueError(f"{label} repeats {key}{indices}")
            if type(value) not in (int, float) or not -FLOAT32_MAX <= value <= FLOAT32_MAX:
                raise ValueError(f"{label} requires a finite float32 value")
            tensor[indices] = float(value)
            seen.add(indices)
        tensors[key] = tensor
    return obj, tensors


def actor_controller(config: Scenario, weights: dict[str, torch.Tensor]) -> Controller:
    """Load only the deployed actor tensors into SB3. The value function is unused."""
    env = UavDownlinkEnv(config)
    hidden = [len(weights["b1"]), len(weights["b2"])]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        policy = ActorCriticPolicy(env.observation_space, env.action_space, lambda _: 0.,
                                   net_arch={"pi": hidden, "vf": hidden}, ortho_init=False)
    env.close()
    policy.requires_grad_(False).eval()
    layers = dict(policy.named_parameters())
    for name, target in PARAMETERS.items():
        layers[target].copy_(weights[name])

    @torch.inference_mode()
    def deploy(envs: list[UavDownlinkEnv], obs: np.ndarray) -> np.ndarray:
        dist = policy.get_distribution(torch.as_tensor(obs))
        if any(not head.logits.isfinite().all() for head in dist.distribution):
            raise ValueError("nonfinite UAV actor logits")
        return dist.get_actions(deterministic=True).numpy()
    return deploy


def actor_spec(config: Scenario, hidden: Sequence[int] = DEFAULT_HIDDEN) -> dict:
    spec = task_spec(config)
    spec["mission"] = (
        "Start at (0,0), fixed altitude, free endpoint. Users are stationary, uniform on the "
        "centered square. Each decision moves at most max_speed*decision_s along the chosen "
        "axis (clipped at boundary). dx,dy in the observation are user minus UAV coordinates. "
        "Full buffers; credited bits go to the single chosen user for the decision interval."
    )
    spec["actor"] = {
        "shapes": shapes(config, hidden),
        "forward": "h1=tanh(W1@obs+b1); h2=tanh(W2@h1+b2); z=W3@h2+b3. "
                   "Independent categorical heads return argmax(z[:5]) and argmax(z[5:]); "
                   "ties go to the first index.",
    }
    return spec
