"""Batched trace-replay environment (contextual-bandit interface).

reset() samples B pass traces, draws a frozen per-episode codebook W
(random / MRT / ZF) and precomputes effective gains q[t] = |H[t]^H W|^2.
step(power) scores the action against the *true* q at step t (strict core)
and returns the observation assembled from the *delayed* q plus current
geometry features -- the action never influences the channel, so this is a
contextual bandit, not a sequential MDP.

All state lives on one device as plain tensors; there is no per-instance
Python loop inside step().
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from enum import StrEnum

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from .core import DifferentiableRSMACore
from .schema import Trace

__all__ = ["BatchedRSMAEnv", "CodebookStrategy", "EnvConfig"]


class CodebookStrategy(StrEnum):
    RANDOM = "random"  # unit-norm complex Gaussian columns (paper default)
    MRT = "mrt"  # matched filter per user, common stream toward the mean channel
    ZF = "zf"  # private streams zero-forced across users, common stream random
    MMSE = "mmse"  # regularized ZF: nulling depth traded against array gain


class EnvConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pt_watt: float
    sigma2_watt: float
    c_th: float = 0.1
    gs_gain_db: float = 0.0  # Additional receiver gain; see preset for project assumptions
    codebook: CodebookStrategy = CodebookStrategy.RANDOM
    obs_delay_steps: int = 1  # RTT mapped to trace steps; 1 = previous step
    geometry_features: bool = True


def sample_codebook(
    h0: Tensor,
    strategy: CodebookStrategy,
    generator: torch.Generator,
    noise_ratio: float = 0.0,
) -> Tensor:
    """Draw a frozen codebook W [Nt, K+1] given the episode-start channel.

    h0: [K, Nt] complex. Columns are unit-norm; column 0 is the common stream.
    noise_ratio is sigma^2/pt in the power units of h0 (including receiver
    gain if h0 excludes it); 0 recovers exact ZF.
    """
    strategy = CodebookStrategy(strategy)  # tolerate raw str (model_copy skips validation)
    k_users, nt = h0.shape
    common = torch.randn(nt, generator=generator, dtype=torch.complex64)
    common = (common / common.norm()).to(h0.dtype)

    if strategy is CodebookStrategy.RANDOM:
        private = torch.randn(nt, k_users, generator=generator, dtype=torch.complex64)
        private = private / private.norm(dim=0)
    elif strategy is CodebookStrategy.MRT:
        # Matched filter under the h^H w inner product: w_k = h_k/||h_k||.
        # (conj(h) would cancel phases instead of aligning them.)
        private = h0.T  # [Nt, K], column k aligned with h_k
        private = private / private.norm(dim=0)
        mean = h0.mean(dim=0)
        common = (mean / mean.norm()).to(h0.dtype)
    elif strategy in (CodebookStrategy.ZF, CodebookStrategy.MMSE):
        # w = H^H (H H^H + loading I)^{-1}: loading 0 zero-forces (needs
        # Nt >= K); loading = sigma^2/pt regularizes -- heavy loading -> MRT,
        # so MMSE survives the correlated-LoS regime where ZF collapses.
        if strategy is CodebookStrategy.MMSE:
            loading = noise_ratio
        elif nt < k_users:
            raise ValueError(f"ZF needs Nt >= K, got Nt={nt}, K={k_users}")
        else:
            loading = 0.0
        a = h0.conj()  # rows h_k^H; A @ W_p diagonal <=> zero leakage
        gram = a @ a.conj().T + loading * torch.eye(k_users, dtype=h0.dtype)
        private = a.conj().T @ torch.linalg.solve(gram, torch.eye(k_users, dtype=gram.dtype))
        private = private / private.norm(dim=0)
    return torch.cat([common.unsqueeze(1), private], dim=1)  # [Nt, K+1]


class BatchedRSMAEnv:
    """B parallel episodes over cached traces; Gymnasium-free tensor API."""

    def __init__(
        self,
        traces: Sequence[Trace],
        config: EnvConfig,
        batch: int,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        if not traces:
            raise ValueError("need at least one trace")
        if config.obs_delay_steps < 0:
            raise ValueError("obs_delay_steps must be >= 0")
        self.traces = list(traces)
        self.config = config
        self.batch = batch
        self.device = torch.device(device)
        self.core = DifferentiableRSMACore(
            pt_watt=config.pt_watt,
            sigma2_watt=config.sigma2_watt,
            c_th=config.c_th,
        )
        self._generator = torch.Generator().manual_seed(seed)

        k, nt = traces[0].k_users, traces[0].nt_antennas
        for tr in self.traces:
            if (tr.k_users, tr.nt_antennas) != (k, nt):
                raise ValueError("all traces must share K and Nt")
            if "env_config" in tr.meta:
                budget = json.loads(tr.meta["env_config"])
                for key in ("pt_watt", "sigma2_watt", "gs_gain_db"):
                    if not math.isclose(getattr(config, key), budget[key], rel_tol=1e-6, abs_tol=0):
                        raise ValueError(
                            f"{key} disagrees with the trace link budget; use its generated preset"
                        )
        self.k_users, self.nt_antennas, self.n_streams = k, nt, k + 1
        self.obs_dim = k * (k + 1) + (3 if config.geometry_features else 0)
        self._geo_scale = torch.tensor([90.0, 1e3, 2e6], device=self.device)
        self._q_tiny = torch.finfo(torch.float32).tiny
        self._gs_gain = 10.0 ** (config.gs_gain_db / 10.0)

        self.q: Tensor = torch.zeros(0)  # [B, T, K, J] effective gains
        self.codebook: Tensor = torch.zeros(0)  # [B, Nt, J]
        self.geometry: Tensor = torch.zeros(0)  # [B, T, 3]
        self._t = 0
        self._t_len = 0

    # -- episode lifecycle ---------------------------------------------------

    def reset(self, *, seed: int | None = None) -> Tensor:
        """Resample traces and codebooks; returns the first observation [B, obs_dim]."""
        if seed is not None:
            self._generator.manual_seed(seed)
        idx = torch.randint(len(self.traces), (self.batch,), generator=self._generator)

        h_list = [self.traces[i].h for i in idx.tolist()]
        t_len = min(h.shape[0] for h in h_list)  # crop to the shortest sampled pass
        h = torch.stack([h[:t_len] for h in h_list])  # [B, T, K, Nt]

        codebooks = [
            sample_codebook(
                h[b, 0],
                self.config.codebook,
                self._generator,
                noise_ratio=self.core.sigma2 / (self.core.pt * self._gs_gain),
            )
            for b in range(self.batch)
        ]
        codebook = torch.stack(codebooks).to(self.device)  # [B, Nt, J]
        h = h.to(self.device)  # heavy q computation runs on the env device

        q = torch.einsum("btkn,bnj->btkj", h.conj(), codebook).abs().square()  # |H^H W|^2
        q = q * self._gs_gain  # boresight GS antenna
        geom = torch.stack(
            [
                torch.stack(
                    [self.traces[i].elevation_deg[:t_len],
                     self.traces[i].doppler_hz[:t_len],
                     self.traces[i].slant_range_m[:t_len]],
                    dim=-1,
                )
                for i in idx.tolist()
            ]
        ).to(self.device)  # [B, T, 3]

        self.q, self.codebook, self.geometry = q, codebook, geom
        self._t, self._t_len = 0, t_len
        return self._observe(0)

    def step(self, power: Tensor) -> tuple[Tensor, Tensor, Tensor, dict]:
        """Act at step t with ``power`` [B, J] on the simplex; advances to t+1."""
        if power.shape != (self.batch, self.n_streams):
            got = tuple(power.shape)
            raise ValueError(f"power must be [{self.batch}, {self.n_streams}], got {got}")
        obs, reward, done, info = self.step_sequence(power.unsqueeze(0))
        return obs, reward[0], done, {name: value[0] for name, value in info.items()}

    @property
    def time_index(self) -> int:
        """Index of the next decision within this episode."""
        return self._t

    def step_sequence(self, power: Tensor) -> tuple[Tensor, Tensor, Tensor, dict]:
        """Score [steps, B, J] powers in one call, within the current episode.

        Observations are action-independent, so this is exactly sequential
        step() scoring. The returned observation/done belong to the last step;
        rewards and info retain the [steps, B, ...] leading dimensions.
        """
        if self._t >= self._t_len:
            raise RuntimeError("episode finished; call reset() to start a new one")
        if power.ndim != 3 or power.shape[1:] != (self.batch, self.n_streams):
            raise ValueError(f"power must be [steps, {self.batch}, {self.n_streams}]")
        steps = power.shape[0]
        if not 0 < steps <= self._t_len - self._t:
            raise ValueError("power sequence must stay within the remaining episode")
        if (not torch.isfinite(power).all() or (power < 0).any()
                or float(power.sum(dim=-1).max()) > self.core.pt * (1 + 1e-3)):
            raise ValueError("power must be finite and nonnegative with sum <= pt")

        q = self.q[:, self._t : self._t + steps].transpose(0, 1)
        out = self.core.forward(
            q.reshape(-1, self.k_users, self.n_streams).to(power.dtype),
            power.reshape(-1, self.n_streams),
        )
        self._t += steps
        done = torch.full((self.batch,), self._t >= self._t_len, device=self.device)
        info = {"violation": out.violation.reshape(steps, self.batch),
                "rate_user": out.rate_user.reshape(steps, self.batch, self.k_users)}
        return self._observe(self._t), out.reward.reshape(steps, self.batch), done, info

    def observations(self, start: int = 0, stop: int | None = None) -> Tensor:
        """All per-step observations [T, B, obs_dim], vectorized.

        Observations never depend on actions (bandit), so this equals
        stepping through the episode and stacking ``_observe(t)``.
        """
        stop = self._t_len if stop is None else stop
        if not 0 <= start <= stop <= self._t_len:
            raise ValueError("observation slice must stay within the episode")
        ts = torch.arange(start, stop, device=self.q.device)
        t_obs = (ts - self.config.obs_delay_steps).clamp_min(0)
        parts = [10.0 * torch.log10(self.q[:, t_obs].clamp_min(self._q_tiny)).flatten(2)]
        if self.config.geometry_features:
            parts.append(self.geometry[:, start:stop] / self._geo_scale)
        return torch.cat(parts, dim=-1).permute(1, 0, 2)  # [B, T, D] -> [T, B, D]

    # -- internals -------------------------------------------------------------

    def _observe(self, t: int) -> Tensor:
        """Observation for decision index t: delayed q (in dB) + scaled geometry.

        q is observed as 10*log10(q) and geometry is affinely scaled
        (elev/90, doppler/1e3, slant/2e6) so all features share a sane range;
        ``self.q`` itself stays linear for the core.
        """
        last = self._t_len - 1
        t_obs = min(max(t - self.config.obs_delay_steps, 0), last)  # clamp to the episode
        parts = [10.0 * torch.log10(self.q[:, t_obs].clamp_min(self._q_tiny)).flatten(1)]
        if self.config.geometry_features:
            parts.append(self.geometry[:, min(t, last)] / self._geo_scale)
        return torch.cat(parts, dim=-1)
