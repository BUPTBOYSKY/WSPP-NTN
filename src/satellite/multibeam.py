"""Ka-band link budget, beam pattern and user geometry for the satellite channel."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .geometry import C_LIGHT, R_EARTH


@dataclass(frozen=True)
class MultibeamConfig:
    """Version-locked Ka/VSAT baseline (38.821 Tables 6.1.1.1-1/-3).

    The fixed 20 GHz gas attenuation follows ITU-R P.676-10 Annex 2 at
    1013.25 hPa dry pressure, 288.15 K and 7.5 g/m^3.
    Frequency, aperture and terminal type stay fixed to avoid mixing cases.
    """

    users_per_beam: int = 10
    gas_zenith_db: float = 0.25766115163921127

# TR 38.821 V16.0.0 Set-1 LEO-600 Ka DL + VSAT.
FREQUENCY_HZ = 20e9
HEIGHT_M = 600e3
HPBW_RAD = math.radians(1.7647)
APERTURE_M = 0.5
TX_GAIN_DBI = 38.5
RX_GAIN_DBI = 39.7
EIRP_DBW_MHZ = 4.0
SYSTEM_BANDWIDTH_HZ = 400e6
ANTENNA_TEMP_K = 150.0
NOISE_FIGURE_DB = 1.2
AMBIENT_TEMP_K = 290.0
BOLTZMANN = 1.380649e-23
SCINTILLATION_DB = (1.08, 0.48, 0.30, 0.22, 0.17, 0.13, 0.12, 0.12, 0.12)


def hex_axial_coords(radius: int) -> Tensor:
    """Hex lattice sorted by tier, so the first 19 beams are always identical."""
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    coords = [(q, r) for q in range(-radius, radius + 1) for r in range(-radius, radius + 1)
              if max(abs(q), abs(r), abs(q + r)) <= radius]
    coords.sort(key=lambda p: (max(abs(p[0]), abs(p[1]), abs(sum(p))), *p))
    return torch.tensor(coords, dtype=torch.int64)


def beam_geometry(elevation_deg: float, tiers: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Boresights on the satellite's nadir UV plane, then ray/sphere intersections."""
    sat = torch.tensor([0.0, 0.0, R_EARTH + HEIGHT_M], dtype=torch.float64)
    elev = math.radians(elevation_deg)
    psi = math.acos(R_EARTH / float(sat[2]) * math.cos(elev)) - elev
    center = R_EARTH * torch.tensor([math.sin(psi), 0.0, math.cos(psi)], dtype=torch.float64)
    center_ray = (center - sat) / (center - sat).norm()
    coords = hex_axial_coords(tiers)
    q, r = coords.double().T
    spacing = math.sqrt(3.0) * math.sin(HPBW_RAD / 2.0)
    uv = torch.stack([q + r / 2.0, r * math.sqrt(3.0) / 2.0], dim=-1) * spacing
    uv += center_ray[:2]
    # UV is fixed perpendicular to the satellite/Earth-center line, not
    # rotated to follow the off-nadir central beam (38.821 Table 6.1.1.1-4).
    rays = torch.cat([uv, -(1.0 - uv.square().sum(-1, keepdim=True)).sqrt()], dim=-1)
    projection = rays @ sat
    disc = projection.square() - (sat.square().sum() - R_EARTH**2)
    valid = torch.isfinite(rays).all(-1) & (disc > 0)
    if not valid[:19].all():
        raise ValueError("an inner measured beam misses Earth; this snapshot is unsupported")
    # At low elevation some outer beams point into space. They have no
    # ground center and are discarded, rather than projected onto a plane.
    coords, rays, projection, disc = coords[valid], rays[valid], projection[valid], disc[valid]
    distance = -projection - disc.sqrt()
    return sat, coords, rays, sat + distance[:, None] * rays


def bessel_field(off_axis_rad: Tensor) -> Tensor:
    """Signed aperture field 2 J1(ka sin θ)/(ka sin θ); boresight field is 1.

    The aperture is the 0.5 m diameter in 38.821 Table 6.1.1.1-1. No physical
    sidelobe floor is added; clamping only avoids log(0) at numerical nulls.
    """
    x = math.pi * APERTURE_M * FREQUENCY_HZ / C_LIGHT * off_axis_rad.sin()
    small = x.abs() < 1e-6
    x_safe = torch.where(small, torch.ones_like(x), x)
    field = 2.0 * torch.special.bessel_j1(x_safe) / x_safe
    field = torch.where(small, 1.0 - x.square() / 8.0, field)
    return torch.where(off_axis_rad <= math.pi / 2.0, field, 0.0)


def clear_sky_loss_db(distance_m: Tensor, elevation_deg: Tensor, gas_zenith_db: float,
                      *, interpolate_scintillation: bool = False) -> Tensor:
    """FSPL + gas + tropospheric scintillation, before antenna gains.

    Static calibration uses nearest 10° table entries. Dynamic LoS uses
    linear interpolation to avoid artificial jumps when crossing a bucket.
    The gas model and scintillation table are valid for visible links >=10°.
    """
    if (distance_m <= 0).any() or (elevation_deg < 10).any():
        raise ValueError("clear-sky links require positive distance and elevation >=10 degrees")
    fspl = 20 * (4 * math.pi * distance_m * FREQUENCY_HZ / C_LIGHT).log10()
    gas = gas_zenith_db / elevation_deg.deg2rad().sin()
    table = torch.tensor(SCINTILLATION_DB, dtype=elevation_deg.dtype, device=elevation_deg.device)
    reference = (elevation_deg / 10 - 1).clamp(0, 8)
    if interpolate_scintillation:
        lower = reference.floor().long()
        upper = (lower + 1).clamp_max(8)
        scintillation = table[lower] + (table[upper] - table[lower]) * (reference - lower)
    else:
        scintillation = table[(reference + 0.5).long()]
    return fspl + gas + scintillation


def _cell_polygon(normal: Tensor, centers: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Clip the spherical Voronoi cell in its tangent gnomonic plane.

    On a sphere nearest-center membership is p·(n_i - n_j) >= 0. With
    p proportional to n_i + x*e1 + y*e2 each constraint becomes linear.
    """
    e1 = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0], dtype=normal.dtype), normal)
    e1 /= e1.norm()
    e2 = torch.linalg.cross(normal, e1)
    basis = torch.stack([e1, e2])
    delta = normal - centers
    coefficients = delta @ basis.T
    constants = delta @ normal
    polygon = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    for (a, b), c in zip(coefficients.tolist(), constants.tolist(), strict=True):
        clipped = []
        for start, end in zip(polygon, [*polygon[1:], polygon[0]], strict=True):
            fs, fe = a * start[0] + b * start[1] + c, a * end[0] + b * end[1] + c
            if (fs >= 0) != (fe >= 0):
                t = fs / (fs - fe)
                clipped.append((start[0] + t * (end[0] - start[0]),
                                start[1] + t * (end[1] - start[1])))
            if fe >= 0:
                clipped.append(end)
        polygon = clipped
        if not polygon:
            raise ValueError("empty ground Voronoi cell")
    vertices = torch.tensor(polygon, dtype=torch.float64)
    if vertices.abs().max() > 0.99:
        raise ValueError("unbounded ground cell; add surrounding beam centers")
    return vertices, basis, torch.cat([coefficients, constants[:, None]], dim=1)


def sample_users(centers_m: Tensor, count: int, seed: int) -> tuple[Tensor, Tensor]:
    """Uniform surface-area sampling of each inner beam's spherical Voronoi cell."""
    gen = torch.Generator().manual_seed(seed)
    normals = centers_m / R_EARTH
    users = []
    for normal in normals[:19]:
        vertices, basis, constraints = _cell_polygon(normal, normals)
        low, high = vertices.amin(0), vertices.amax(0)
        accepted = []
        remaining = count
        for _ in range(1000):
            candidates = low + torch.rand((max(32, 2 * remaining), 2), generator=gen,
                                           dtype=torch.float64) * (high - low)
            inside = (candidates @ constraints[:, :2].T + constraints[:, 2] >= -1e-14).all(-1)
            norm = (1.0 + candidates.square().sum(-1)).sqrt()
            # Gnomonic area element is (1 + x² + y²)^(-3/2).
            area_accept = torch.rand(len(candidates), generator=gen, dtype=torch.float64) < norm**-3
            selected = candidates[inside & area_accept][:remaining]
            accepted.append(selected)
            remaining -= len(selected)
            if remaining == 0:
                break
        if remaining:
            raise RuntimeError("Voronoi sampling failed to converge")
        xy = torch.cat(accepted)
        unit = normal + xy @ basis
        users.append(R_EARTH * unit / unit.norm(dim=-1, keepdim=True))
    return torch.cat(users), torch.arange(19).repeat_interleave(count)


def noise_power_watt(bandwidth_hz: float) -> float:
    """Receiver-input k*Tsys*B; equivalent to 38.821 Eq. 6.1.3.1-3's G/T."""
    system_temp = ANTENNA_TEMP_K + AMBIENT_TEMP_K * (10**(NOISE_FIGURE_DB / 10) - 1)
    return BOLTZMANN * system_temp * bandwidth_hz
