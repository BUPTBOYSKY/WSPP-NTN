"""Trace schema: generator-agnostic storage for one satellite pass.

A Trace carries the raw per-step channel H in C^{K x Nt} plus geometry
features; effective gains q = |H^H W|^2 are computed at episode time so the
precoding strategy stays an offline choice. Persisted via safetensors with
the complex channel split into real/imag halves (complex dtypes unsupported)
and provenance kept as JSON metadata.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

__all__ = ["Trace"]

_GEOMETRY_KEYS = ("elevation_deg", "doppler_hz", "slant_range_m")


@dataclass(slots=True)
class Trace:
    """One satellite pass at the trace-generation sampling interval.

    Attributes:
        h: [T, K, Nt] complex64 channel vectors h_k(t).
        elevation_deg: [T] elevation angle at the GS cluster.
        doppler_hz: [T] reference LoS Doppler feature [Hz] from pass geometry.
            This field alone does not imply compensation was applied to h.
        slant_range_m: [T] satellite-to-GS slant range.
        meta: provenance (generator config snapshot, seeds, TLE id, ...).
    """

    h: torch.Tensor
    elevation_deg: torch.Tensor
    doppler_hz: torch.Tensor
    slant_range_m: torch.Tensor
    meta: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        t_len = self.h.shape[0]
        if not self.h.is_complex():
            raise ValueError(f"h must be complex, got {self.dtype}")
        for name in _GEOMETRY_KEYS:
            tensor = getattr(self, name)
            if tensor.shape != (t_len,):
                raise ValueError(f"{name} must have shape [{t_len}], got {tensor.shape}")
        for name in ("h", *_GEOMETRY_KEYS):
            if not torch.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} must be finite (no NaN/inf)")

    @property
    def t_len(self) -> int:
        return int(self.h.shape[0])

    @property
    def k_users(self) -> int:
        return int(self.h.shape[1])

    @property
    def nt_antennas(self) -> int:
        return int(self.h.shape[2])

    # -- persistence --------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "h_re": self.h.real.contiguous(),
            "h_im": self.h.imag.contiguous(),
            **{name: getattr(self, name).contiguous() for name in _GEOMETRY_KEYS},
        }
        save_file(tensors, str(path), metadata={"meta": json.dumps(self.meta)})

    @classmethod
    def load(cls, path: str | Path) -> Trace:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = json.loads(f.metadata()["meta"]) if f.metadata() else {}
        tensors = load_file(str(path))
        return cls(
            h=torch.complex(tensors["h_re"], tensors["h_im"]),
            **{name: tensors[name] for name in _GEOMETRY_KEYS},
            meta=meta,
        )
