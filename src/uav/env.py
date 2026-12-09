"""Finite-horizon UAV trajectory and downlink scheduling in Gymnasium."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .radio import SLOT_S, NrDownlink

# Horizontal unit displacements in the action order hover, east, west, north, south.
MOVES = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)], dtype=np.float64)


class RewardMetric(StrEnum):
    MEAN_USER = "mean_user_mbps"


@dataclass(frozen=True)
class Scenario:
    users: int = 4
    side_m: float = 1_000.0
    altitude_m: float = 100.0
    max_speed_m_s: float = 20.0
    decisions: int = 64
    slots_per_decision: int = 1_000
    tx_dbm: float = 10.0
    noise_figure_db: float = 7.0
    gap_db: float = 3.0
    qos_mbps: float = 4.0  # Reporting threshold for per-user mission-average throughput.

    def __post_init__(self) -> None:
        for value in (self.users, self.decisions, self.slots_per_decision):
            if type(value) is not int or value < 1:
                raise ValueError("user, decision and slot counts must be positive integers")
        for value in (self.side_m, self.altitude_m, self.max_speed_m_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("geometry and maximum speed must be finite and positive")
        for value in (self.noise_figure_db, self.gap_db, self.qos_mbps):
            if not math.isfinite(value) or value < 0:
                raise ValueError("noise figure, SNR gap and QoS threshold must be nonnegative")
        if not math.isfinite(self.tx_dbm):
            raise ValueError("transmit power must be finite")

    @property
    def decision_s(self) -> float:
        return SLOT_S * self.slots_per_decision

    @property
    def mission_s(self) -> float:
        return self.decisions * self.decision_s


class UavDownlinkEnv(gym.Env):
    """One UAV serves stationary users with observations of shape [3 + 4*K].

    Grants use the midpoint of the move by default. Endpoint sampling uses the UAV
    position after the move for both delivered bits and cumulative service accounting.
    """

    def __init__(
        self, config: Scenario = Scenario(), layout_seeds: Sequence[int] = (), *,
        sample_at_endpoint: bool = False,
        reward_metric: RewardMetric = RewardMetric.MEAN_USER,
    ) -> None:
        super().__init__()
        self.config = config
        self.layout_seeds = tuple(layout_seeds)
        self.sample_at_endpoint = sample_at_endpoint
        self.reward_metric = RewardMetric(reward_metric)
        self.radio = NrDownlink(config.tx_dbm, config.noise_figure_db, config.gap_db)
        self.action_space = spaces.MultiDiscrete([len(MOVES), config.users])
        self.observation_space = spaces.Box(-1.0, 1.0, (3 + 4 * config.users,), dtype=np.float32)
        self.position = np.zeros(2)
        self.users_xy = np.zeros((config.users, 2))
        self.bits = np.zeros(config.users, dtype=np.int64)
        self.elapsed = config.decisions  # reset is required before step
        self.layout_seed = 0
        self.travel_m = 0.0
        self.outage_slots = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        super().reset(seed=seed)
        if self.layout_seeds:
            self.layout_seed = int(self.np_random.choice(self.layout_seeds))
        elif seed is None:
            self.layout_seed = int(self.np_random.integers(2**32))
        else:
            self.layout_seed = seed
        rng = np.random.default_rng(self.layout_seed)
        half = self.config.side_m / 2
        self.users_xy = rng.uniform(-half, half, size=(self.config.users, 2))
        self.position.fill(0)
        self.bits.fill(0)
        self.elapsed = 0
        self.travel_m = 0.0
        self.outage_slots = 0
        return self._observation(), {"layout_seed": self.layout_seed}

    def next_position(self, move: int | np.ndarray) -> np.ndarray:
        """End position(s) in meters after a speed-limited and boundary-clipped command."""
        c = self.config
        return np.clip(self.position + MOVES[move] * c.max_speed_m_s * c.decision_s,
                       -c.side_m / 2, c.side_m / 2)

    def _observation(self) -> np.ndarray:
        c = self.config
        relative = self.users_xy - self.position
        rank = self.radio.rank((relative**2).sum(axis=1) + c.altitude_m**2)
        block_fraction = self.radio.block_bits[rank] / self.radio.max_block_bits
        gap = self.bits.mean() - self.bits
        normalized_gap = gap / (self.radio.max_block_bits * c.slots_per_decision + np.abs(gap))
        users = np.column_stack((relative / c.side_m, block_fraction, normalized_gap))
        return np.concatenate((2 * self.position / c.side_m, [1 - self.elapsed / c.decisions],
                               users.ravel())).astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.elapsed >= self.config.decisions:
            raise RuntimeError("reset the environment before starting a mission")
        action = np.asarray(action)
        if not np.issubdtype(action.dtype, np.integer) or not self.action_space.contains(action):
            raise ValueError("action must be a valid integer pair [movement, scheduled user]")
        c = self.config
        move, user = action
        dest = self.next_position(move)
        link_position = dest if self.sample_at_endpoint else (self.position + dest) / 2
        delta = self.users_xy[user] - link_position
        rank = self.radio.rank(float(delta @ delta) + c.altitude_m**2)
        delivered = int(self.radio.block_bits[rank]) * c.slots_per_decision
        self.bits[user] += delivered
        self.travel_m += float(np.linalg.norm(dest - self.position))
        self.outage_slots += c.slots_per_decision if delivered == 0 else 0
        self.position = dest
        self.elapsed += 1
        # All active users share the denominator, including users without a grant.
        reward = delivered / (c.users * c.decision_s * 1e6)
        info = {"user": int(user), "mcs": int(self.radio.mcs[rank]),
                "slot_tb_bits": int(self.radio.block_bits[rank]), "delivered_bits": delivered}
        return self._observation(), reward, self.elapsed == c.decisions, False, info
