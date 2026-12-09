"""A zero-initialized MLP whose weights come exclusively from an API reply."""

from __future__ import annotations

import json
import math
import re

import torch
from torch import Tensor, nn

from ..satellite.env import EnvConfig
from ..solver.base import BaseSolver

class APIWeightSolver(nn.Module, BaseSolver):
    """Fixed architecture; no designed policy weights or runtime API calls."""

    def __init__(self, config: EnvConfig, hidden: int = 32, device: str = "cpu") -> None:
        super().__init__()
        if not 1 <= hidden <= 256:
            raise ValueError('hidden must be between 1 and 256')
        if not math.isfinite(config.pt_watt) or config.pt_watt <= 0:
            raise ValueError('pt_watt must be finite and positive')
        self.obs_dim = 12 + 3 * config.geometry_features
        self.pt = config.pt_watt
        layers = []
        for i, (inputs, outputs) in enumerate(zip(
            (self.obs_dim, hidden, hidden), (hidden, hidden, 4), strict=True
        )):
            layer = nn.Linear(inputs, outputs, device='meta')
            layer.weight = nn.Parameter(torch.zeros(outputs, inputs), requires_grad=False)
            layer.bias = nn.Parameter(torch.zeros(outputs), requires_grad=False)
            layers.append(layer)
            if i < 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers).to(device)
        self.eval()

    def forward(self, obs: Tensor) -> Tensor:
        return torch.softmax(self.net(obs), dim=-1) * self.pt

    @torch.no_grad()
    def act(self, obs: Tensor) -> Tensor:
        return self(obs)


def _indices(value: object, size: int) -> list[int]:
    if value is None:
        return list(range(size))
    if (not isinstance(value, list) or not value
            or any(type(i) is not int or not 0 <= i < size for i in value)
            or len(value) != len(set(value))):
        raise ValueError('indices must be a nonempty list of distinct in-range integers')
    return value


def _finite_json_number(value: str) -> None:
    raise ValueError(f'non-finite JSON number: {value}')


def policy_from_reply(content: str, config: EnvConfig, hidden: int = 32) -> APIWeightSolver:
    """Apply numeric assignments as data. Never execute model-generated code.

    All unspecified weights stay zero. Values are scalar or exactly match
    the selected block. Validation is atomic and runs no forward passes.
    """
    match = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', content.strip(), flags=re.S)
    proposal = json.loads(match[1] if match else content, parse_constant=_finite_json_number)
    if (not isinstance(proposal, dict) or 'edits' not in proposal
            or set(proposal) - {'explanation', 'edits'}
            or not isinstance(proposal['edits'], list)
            or not isinstance(proposal.get('explanation', ''), str)):
        raise ValueError('reply must be a JSON object with edits and optional explanation')
    policy = APIWeightSolver(config, hidden)
    tensors = {name.removeprefix('net.'): value.clone()
               for name, value in policy.state_dict().items()}
    for edit in proposal['edits']:
        if (not isinstance(edit, dict) or not {'tensor', 'value'} <= set(edit)
                or set(edit) - {'tensor', 'rows', 'cols', 'value'}
                or not isinstance(edit['tensor'], str) or edit['tensor'] not in tensors):
            raise ValueError('invalid tensor assignment')
        target = tensors[edit['tensor']]
        rows = _indices(edit.get('rows'), target.shape[0])
        if target.ndim == 1 and 'cols' in edit:
            raise ValueError('bias assignments cannot specify cols')
        cols = _indices(edit.get('cols'), target.shape[1]) if target.ndim == 2 else None
        shape = (len(rows), len(cols)) if cols is not None else (len(rows),)
        try:
            value = torch.tensor(edit['value'], dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            raise ValueError('assignment must contain finite numeric values') from exc
        if not torch.isfinite(value).all() or (value.ndim != 0 and tuple(value.shape) != shape):
            raise ValueError('assignment must be finite and scalar or match the selected block')
        if cols is None:
            target[rows] = value
        else:
            target[torch.tensor(rows)[:, None], torch.tensor(cols)[None, :]] = value
    policy.load_state_dict({'net.' + name: value for name, value in tensors.items()})
    return policy
