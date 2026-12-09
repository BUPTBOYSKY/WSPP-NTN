"""Single-layer FR1 NR downlink with a full-band TDMA grant.

TS 38.104 Table 5.3.2-1 gives 52 PRBs at 10 MHz / 15 kHz. py3gpp supplies
TS 38.214 Table 5.1.3.1-1 and the transport block calculation in 5.1.3.2.
Link adaptation uses a project SNR-gap model over a free-space LoS channel.
"""

import math

import numpy as np
from py3gpp import nrPDSCHMCSTables, nrTBS

CARRIER_HZ = 2.14e9
CHANNEL_BANDWIDTH_HZ = 10e6
SCS_HZ = 15e3
PRBS = 52
OCCUPIED_BANDWIDTH_HZ = PRBS * 12 * SCS_HZ
SLOT_S = 0.001
# 12 scheduled OFDM symbols and 12 reserved reference REs per PRB.
DATA_RE_PER_PRB = 12 * 12 - 12


class NrDownlink:
    """Lookup a transport block (bits per 1 ms slot) from slant distance squared (m²)."""

    def __init__(self, tx_dbm: float, noise_figure_db: float, gap_db: float) -> None:
        noise_dbm = -174 + 10 * math.log10(OCCUPIED_BANDWIDTH_HZ) + noise_figure_db
        gain_at_1m = (299_792_458 / (4 * math.pi * CARRIER_HZ)) ** 2
        self.snr_at_1m = 10 ** ((tx_dbm - noise_dbm) / 10) * gain_at_1m

        table = nrPDSCHMCSTables().QAM64Table
        # Table entries 16 and 17 switch modulation and are out of efficiency order.
        entries = []
        for mcs in range(29):
            rate = float(table.Rate(mcs))
            efficiency = int(table.Qm(mcs)) * rate
            bits = nrTBS(table.Modulation(mcs), 1, PRBS, DATA_RE_PER_PRB, rate)
            entries.append((efficiency, mcs, int(bits)))
        entries.sort()
        efficiency, indices, bits = zip(*entries, strict=True)
        self.min_snr = np.expm1(np.log(2.0) * np.array(efficiency)) * 10 ** (gap_db / 10)
        self.mcs = np.array([-1, *indices])
        self.block_bits = np.array([0, *bits], dtype=np.int64)
        self.max_block_bits = int(self.block_bits.max())

    def rank(self, distance_squared_m2: np.ndarray | float) -> np.ndarray | np.integer:
        """Rank 0 is outage. All ranks above 0 select an eligible MCS."""
        return np.searchsorted(self.min_snr, self.snr_at_1m / distance_squared_m2, side="right")
