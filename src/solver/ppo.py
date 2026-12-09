"""PPO with a Dirichlet policy over stream powers and immediate-reward advantages."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..satellite.env import BatchedRSMAEnv
from .base import BaseSolver

__all__ = ["DirichletPPO", "collect_rollout"]


def collect_rollout(
    env: BatchedRSMAEnv, agent: DirichletPPO, steps: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return aligned (state, action, logp, reward) tensors.

    Batch independent decisions within each episode. Store the observation
    used to sample each action; resets change only the next decision.
    """
    obs_l, act_l, logp_l, rew_l = [], [], [], []
    if steps <= 0:
        raise ValueError("rollout steps must be positive")
    while steps:
        count = min(steps, env.q.shape[1] - env.time_index)
        states = env.observations(env.time_index, env.time_index + count).flatten(0, 1)
        action, logp = agent.act_sample(states)
        powers = action.reshape(count, env.batch, env.n_streams) * env.core.pt
        _, reward, done, _ = env.step_sequence(powers)
        obs_l.append(states)
        act_l.append(action)
        logp_l.append(logp)
        rew_l.append(reward.flatten())
        steps -= count
        if bool(done[0]):
            env.reset()
    return torch.cat(obs_l), torch.cat(act_l), torch.cat(logp_l), torch.cat(rew_l)


class DirichletPPO(BaseSolver):
    """Dirichlet actor + MLP critic over the stream-power simplex."""

    def __init__(
        self,
        obs_dim: int,
        n_streams: int,
        pt_watt: float,
        hidden: int = 128,
        lr: float = 3e-4,
        clip: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)  # module init draws from the global RNG
        self.pt = float(pt_watt)
        self.n_streams = n_streams
        self.clip = clip
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.device = torch.device(device)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_streams),
        ).to(self.device)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        ).to(self.device)
        self.opt = torch.optim.Adam(
            [*self.actor.parameters(), *self.critic.parameters()], lr=lr
        )

    def _alpha(self, obs: Tensor) -> Tensor:
        return nn.functional.softplus(self.actor(obs)).clamp_min(1e-3)

    @torch.no_grad()
    def act(self, obs: Tensor) -> Tensor:
        """Deterministic policy (Dirichlet mean) as simplex powers [B, J]."""
        alpha = self._alpha(obs)
        return alpha / alpha.sum(dim=-1, keepdim=True) * self.pt

    def act_sample(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Sampled simplex fractions [B, J] and their log probs [B].

        Both detached: the old log probs are constants of the PPO ratio, and
        keeping their graph would be re-backwarded inside update().
        """
        dist = torch.distributions.Dirichlet(self._alpha(obs))
        action = dist.sample()  # torch.distributions samples under no_grad
        return action, dist.log_prob(action).detach()

    def value(self, obs: Tensor) -> Tensor:
        return self.critic(obs).squeeze(-1)

    def evaluate_actions(self, obs: Tensor, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        dist = torch.distributions.Dirichlet(self._alpha(obs))
        return dist.log_prob(action), dist.entropy(), self.value(obs)

    def update(
        self,
        obs: Tensor,
        action: Tensor,
        logp_old: Tensor,
        reward: Tensor,
        epochs: int = 4,
        minibatch: int = 8192,
    ) -> dict[str, float]:
        """One PPO iteration over a flattened rollout (gamma = 0: return = reward)."""
        n = obs.shape[0]
        with torch.no_grad():
            adv = reward - self.value(obs)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = {"policy_loss": 0.0, "value_loss": 0.0}
        steps = 0
        for _ in range(epochs):
            perm = torch.randperm(n, device=obs.device)
            for start in range(0, n, minibatch):
                mb = perm[start : start + minibatch]
                logp, entropy, value = self.evaluate_actions(obs[mb], action[mb])
                ratio = (logp - logp_old[mb]).exp()
                surr = ratio * adv[mb]
                clipped = ratio.clamp(1.0 - self.clip, 1.0 + self.clip) * adv[mb]
                policy_loss = -torch.minimum(surr, clipped).mean()
                value_loss = (value - reward[mb]).square().mean()
                loss = (
                    policy_loss
                    + self.vf_coef * value_loss
                    - self.ent_coef * entropy.mean()
                )
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    [*self.actor.parameters(), *self.critic.parameters()], 0.5
                )
                self.opt.step()
                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                steps += 1
        return {k: v / steps for k, v in stats.items()}
