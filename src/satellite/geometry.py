"""Earth-fixed circular orbit and per-user link geometry for LoS replay."""

from __future__ import annotations

import math

import torch

__all__ = ["circular_orbit_ecef", "link_geometry"]

C_LIGHT = 2.99792458e8
R_EARTH = 6371.0e3
MU_EARTH = 3.986004418e14
EARTH_ROTATION_RAD_S = 7.2921150e-5


def circular_orbit_ecef(
    time_s: torch.Tensor, height_m: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions/velocities [T,3] for a polar circular orbit in ECEF.

    At t=0 the satellite is above (R_Earth, 0, 0) and travels southward.
    Earth rotation is included; J2, eccentricity and light-time retardation
    are omitted. This deterministic ephemeris is not a TLE propagator.
    """
    if height_m <= 0 or not math.isfinite(height_m):
        raise ValueError("height_m must be finite and positive")
    if time_s.ndim != 1 or not torch.isfinite(time_s).all():
        raise ValueError("time_s must be a finite vector")
    t = time_s.double()
    radius = R_EARTH + height_m
    omega = math.sqrt(MU_EARTH / radius**3)
    orbit, rotation = omega * t, EARTH_ROTATION_RAD_S * t
    x = radius * orbit.cos()
    z = -radius * orbit.sin()
    vx = -radius * omega * orbit.sin()
    vz = -radius * omega * orbit.cos()
    position = torch.stack([x * rotation.cos(), -x * rotation.sin(), z], dim=-1)
    velocity = torch.stack([
        vx * rotation.cos() - EARTH_ROTATION_RAD_S * x * rotation.sin(),
        -vx * rotation.sin() - EARTH_ROTATION_RAD_S * x * rotation.cos(),
        vz,
    ], dim=-1)
    return position, velocity


def link_geometry(
    satellite_m: torch.Tensor, velocity_m_s: torch.Tensor,
    ground_m: torch.Tensor, frequency_hz: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-user (range_m, elevation_deg, Doppler_hz), each [T,U].

    All coordinates/velocities are ECEF, ground terminals are stationary.
    Doppler is received-minus-transmitted frequency: approaching is positive,
    receding is negative, f_D = -f_c/c * d(range)/dt.
    """
    if satellite_m.ndim != 2 or satellite_m.shape[-1] != 3:
        raise ValueError("satellite_m must have shape [T,3]")
    if velocity_m_s.shape != satellite_m.shape or ground_m.ndim != 2 or ground_m.shape[-1] != 3:
        raise ValueError("velocity must match satellite positions; ground_m must be [U,3]")
    if not math.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be finite and positive")
    satellite, ground = satellite_m.double(), ground_m.double()
    relative = satellite[:, None, :] - ground[None, :, :]
    distance = relative.norm(dim=-1)
    direction = relative / distance[..., None]
    normal = ground / ground.norm(dim=-1, keepdim=True)
    elevation = (direction * normal).sum(-1).clamp(-1, 1).asin().rad2deg()
    radial_velocity = (direction * velocity_m_s.double()[:, None, :]).sum(-1)
    doppler = -radial_velocity * frequency_hz / C_LIGHT
    return distance, elevation, doppler
