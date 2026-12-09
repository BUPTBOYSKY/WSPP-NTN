"""Interface for policies that map satellite observations to stream powers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor

__all__ = ["BaseSolver"]


class BaseSolver(ABC):
    """A power-allocation policy over the J = K+1 stream simplex."""

    @abstractmethod
    def act(self, obs: Tensor) -> Tensor:
        """Map observations [B, obs_dim] to powers [B, J] with sum == pt."""
