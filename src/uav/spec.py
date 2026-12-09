"""Machine-readable UAV task and radio specification."""

from dataclasses import asdict

from .env import RewardMetric, Scenario
from .radio import CARRIER_HZ, CHANNEL_BANDWIDTH_HZ, DATA_RE_PER_PRB, PRBS, SCS_HZ, SLOT_S


MEAN_RATE_OBJECTIVE = (
    "Maximize mean user throughput in Mbit/s. Within each layout, average mission throughput "
    "over all active users, including users with zero delivered bits. Weight layouts equally."
)


def task_spec(config: Scenario, *, reward_metric: RewardMetric = RewardMetric.MEAN_USER) -> dict:
    """Machine-readable state, action and objective for policies on this task."""
    RewardMetric(reward_metric)
    reward = ("delivered bits in this decision / (users * decision seconds * 1e6); "
              "the mean step reward equals mean user throughput over the mission in Mbit/s")
    return {
        "scenario": asdict(config), "decision_s": config.decision_s,
        "downlink": {
            "access": "single-layer FDD downlink; all PRBs granted to one UE per slot",
            "carrier_hz": CARRIER_HZ, "bandwidth_hz": CHANNEL_BANDWIDTH_HZ, "prbs": PRBS,
            "scs_hz": SCS_HZ, "slot_s": SLOT_S, "data_re_per_prb": DATA_RE_PER_PRB,
            "link": "free-space LoS, ideal link adaptation at the midpoint of each decision",
            "adaptation": "TS 38.214 table 1; Qm*R <= log2(1+SNR/gap); ideal TB delivery",
        },
        "observation": {
            "size": 3 + 4 * config.users,
            "prefix": ["x/(side/2)", "y/(side/2)", "fraction of mission remaining"],
            "per_user": ["dx/side", "dy/side", "current TB bits/max TB bits",
                         "service deficit / (max bits per decision + abs(deficit)); "
                         "deficit = mean cumulative user bits - own cumulative bits"],
        },
        "action": {"type": "MultiDiscrete", "sizes": [5, config.users],
                   "movement": ["hover", "east", "west", "north", "south"],
                   "user": "zero-based index given the exclusive downlink grant"},
        "reward": reward,
    }
