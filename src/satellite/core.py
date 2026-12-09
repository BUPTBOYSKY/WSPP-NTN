"""Differentiable RSMA physical kernel (Huang et al., IEEE WCL 2022, Eqs. 5-8).

Conventions:
- Shapes are B (batch), K (users), J = K + 1 (streams; column 0 is common).
- ``q_gains[b, k, j] = |h_k^H w_j|^2`` are effective power gains (linear).
- ``power[b, j]`` are stream transmit powers in watts; the caller keeps them
  on the simplex sum(p) <= pt (the core never enforces this, so optimizers
  may probe interior points).
- Rates are bps/Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["CoreOutput", "DifferentiableRSMACore"]


@dataclass(slots=True)
class CoreOutput:
    """Per-user rate diagnostics and the thresholded sum-rate reward."""

    reward: Tensor  # [B] sum rate (bps/Hz)
    violation: Tensor  # [B] fraction of users below the rate threshold
    rate_common: Tensor  # [B] common-stream rate (minimum across users)
    rate_user: Tensor  # [B, K] per-user rate before threshold truncation
    sinr_common: Tensor  # [B, K]
    sinr_private: Tensor  # [B, K]


class DifferentiableRSMACore(torch.nn.Module):
    """RSMA rate computation over effective gains ``q[k, j] = |h_k^H w_j|^2``."""

    def __init__(
        self,
        pt_watt: float,
        sigma2_watt: float,
        c_th: float,
    ) -> None:
        super().__init__()
        self.pt = float(pt_watt)
        self.sigma2 = float(sigma2_watt)
        self.c_th = float(c_th)

    def forward(self, q_gains: Tensor, power: Tensor) -> CoreOutput:
        """Score stream powers against effective gains.

        Args:
            q_gains: [B, K, J] effective power gains, column 0 = common stream.
            power: [B, J] nonnegative stream powers in watts.
        """
        k_users = q_gains.size(1)
        q_c, q_p = q_gains[..., 0], q_gains[..., 1:]  # [B,K], [B,K,K]
        p_c, p_p = power[..., 0:1], power[..., 1:]  # [B,1], [B,K]

        # Received power of every private stream at each user (Eq. 5 denominator).
        rx_private = torch.einsum("bkj,bj->bk", q_p, p_p)
        sinr_c = p_c * q_c / (rx_private + self.sigma2)  # Eq. (5)
        desired = p_p * torch.diagonal(q_p, dim1=-2, dim2=-1)
        sinr_p = desired / (rx_private - desired + self.sigma2)  # Eq. (6)

        rate_c_all = torch.log2(1.0 + sinr_c)
        rate_p = torch.log2(1.0 + sinr_p)
        rate_c = rate_c_all.min(dim=-1).values
        rate_user = rate_c.unsqueeze(-1) / k_users + rate_p

        above = rate_user >= self.c_th
        reward = rate_user.masked_fill(~above, 0.0).sum(-1)
        return CoreOutput(
            reward=reward,
            violation=(~above).float().mean(-1),
            rate_common=rate_c,
            rate_user=rate_user,
            sinr_common=sinr_c,
            sinr_private=sinr_p,
        )
