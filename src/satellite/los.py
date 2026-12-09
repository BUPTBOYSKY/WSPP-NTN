"""Dynamic clear-sky LoS trace for an isolated cooperative beam cluster.

Four ideal coherent beam ports, one phase center, three fixed VSATs in
separate ground cells. The ports track fixed ground beam centers. Per-UE
carrier phase (including common Doppler) is analytically tracked out; H
retains the signed Bessel field and continuous geometric link amplitudes.
This generates effective narrowband channels, not sampled RF waveforms.
"""

from __future__ import annotations

import json
import math

import torch
from torch import Tensor

from .env import EnvConfig
from .geometry import circular_orbit_ecef, link_geometry
from .multibeam import (
    EIRP_DBW_MHZ,
    FREQUENCY_HZ,
    HEIGHT_M,
    RX_GAIN_DBI,
    SYSTEM_BANDWIDTH_HZ,
    TX_GAIN_DBI,
    MultibeamConfig,
    beam_geometry,
    bessel_field,
    clear_sky_loss_db,
    noise_power_watt,
    sample_users,
)
from .schema import Trace

# First three ports have scheduled UEs; the fourth assists the same streams.
PORT_COORDS = ((0, 0), (1, 0), (0, 1), (-1, 0))


def los_env_config() -> EnvConfig:
    """Total conducted sum-power for four ports; Rx gain is already in H.

    This is a cooperative sum-power research constraint. It does not enforce
    four independent per-feed amplifiers' power limits.
    """
    per_port = 10 ** ((EIRP_DBW_MHZ - TX_GAIN_DBI) / 10) * (SYSTEM_BANDWIDTH_HZ / 1e6)
    return EnvConfig(
        pt_watt=len(PORT_COORDS) * per_port,
        sigma2_watt=noise_power_watt(SYSTEM_BANDWIDTH_HZ),
        c_th=0.5, gs_gain_db=0.0, codebook="mmse", obs_delay_steps=1,
    )


def los_channel(satellite_m: Tensor, ground_m: Tensor, beam_centers_m: Tensor,
                gas_zenith_db: float) -> Tensor:
    """[T,K,N] phase-tracked h_k for the existing h_k^H w convention.

    Co-located ideal beam ports share a propagation phase at each UE. Its
    removal leaves all fixed-W |h_k^H w_j|² unchanged. Aperture sidelobes
    keep their field sign (the π shift across a Bessel null).
    """
    zero_velocity = torch.zeros_like(satellite_m)
    distance, elevation, _ = link_geometry(satellite_m, zero_velocity, ground_m, FREQUENCY_HZ)
    rays = beam_centers_m[None, :, :] - satellite_m[:, None, :]
    rays = rays / rays.norm(dim=-1, keepdim=True)
    user_direction = ground_m[None, :, :] - satellite_m[:, None, :]
    user_direction = user_direction / distance[..., None]
    cosine = torch.einsum("tki,tni->tkn", user_direction, rays)
    field = bessel_field(cosine.clamp(-1, 1).acos())
    loss = clear_sky_loss_db(distance, elevation, gas_zenith_db,
                             interpolate_scintillation=True)
    amplitude = 10 ** ((TX_GAIN_DBI + RX_GAIN_DBI - loss) / 20)
    return (amplitude[..., None] * field).to(torch.complex64)


def generate_los_pass(seed: int = 0, *, decision_hz: float = 10.0,
                      duration_s: float = 480.0) -> Trace:
    """Draw a fixed three-UE drop and export its complete moving LoS pass.

    Trace geometry features describe the central ground reference.
    All samples must keep the selected UEs and pointing centers above 10°;
    a shorter duration is required if that cannot be satisfied.
    """
    if not math.isfinite(decision_hz) or decision_hz <= 0:
        raise ValueError("decision_hz must be finite and positive")
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be finite and positive")
    config = MultibeamConfig()
    _, coords, _, centers = beam_geometry(90, tiers=4)
    all_users, _ = sample_users(centers, count=config.users_per_beam, seed=seed)
    indices = torch.tensor([coords.tolist().index(list(coord)) for coord in PORT_COORDS])

    def rotate(points: Tensor) -> Tensor:
        return torch.stack([points[:, 2], points[:, 1], -points[:, 0]], dim=-1)

    ground = rotate(all_users[indices[:3] * config.users_per_beam])
    targets = rotate(centers[indices])
    half_steps = max(1, int(duration_s * decision_hz / 2))
    times = torch.arange(-half_steps, half_steps + 1, dtype=torch.float64) / decision_hz
    satellite, velocity = circular_orbit_ecef(times, HEIGHT_M)
    _, elevation, _ = link_geometry(satellite, velocity, ground, FREQUENCY_HZ)
    ref_distance, ref_elevation, ref_doppler = link_geometry(
        satellite, velocity, targets, FREQUENCY_HZ
    )
    if min(float(elevation.min()), float(ref_elevation.min())) < 10:
        raise ValueError("pass exceeds the >=10 degree visibility interval; shorten duration_s")
    h = los_channel(satellite, ground, targets, config.gas_zenith_db)
    env_config = los_env_config()
    return Trace(
        h=h,
        elevation_deg=ref_elevation[:, 0].float(),
        doppler_hz=ref_doppler[:, 0].float(),
        slant_range_m=ref_distance[:, 0].float(),
        meta={
            "generator": "dynamic-los-beam-cluster-v1",
            "seed": str(seed),
            "decision_hz": str(decision_hz),
            "time_start_s": str(float(times[0])),
            "duration_s": str(float(times[-1] - times[0])),
            "port_coords": json.dumps(PORT_COORDS),
            "ue_positions_ecef_m": json.dumps(ground.tolist()),
            "beam_centers_ecef_m": json.dumps(targets.tolist()),
            "env_config": env_config.model_dump_json(),
            "geometry_mode": "per-user-ecef; observation-features=central-beam-reference",
            "phase_model": "ideal coherent colocated beam ports; per-UE scalar phase tracked out",
            "beam_model": "Earth-fixed center tracking; signed 0.5m circular-aperture field",
            "scope": "isolated 4-port Ka-band cluster; other beams off; no scattering/rain/ICI",
            "constraint": "cooperative sum-power; no per-feed power caps",
            "scintillation": "linear interpolation of 38.811 elevation table",
        },
    )
