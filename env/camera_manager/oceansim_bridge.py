"""OceanSim underwater optical imaging bridge (Beer-Lambert attenuation & backscatter)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class OceanSimOptics:
    """Applies OceanSim-style physical underwater light attenuation and veiling backscatter."""

    attenuation_coeff: tuple[float, float, float] = (0.45, 0.12, 0.08)
    backscatter_color: tuple[float, float, float] = (0.04, 0.22, 0.34)
    turbidity: float = 0.25
    max_visibility_m: float = 25.0

    @classmethod
    def from_config(cls, sim_cfg: dict[str, Any], overrides: dict[str, Any] | None = None) -> OceanSimOptics:
        ocean = dict(sim_cfg.get("oceansim", {}))
        if overrides:
            ocean.update(overrides)
        atten = tuple(float(x) for x in ocean.get("attenuation_coeff", [0.45, 0.12, 0.08]))
        back = tuple(float(x) for x in ocean.get("backscatter_color", [0.04, 0.22, 0.34]))
        return cls(
            attenuation_coeff=atten,  # type: ignore[arg-type]
            backscatter_color=back,  # type: ignore[arg-type]
            turbidity=float(ocean.get("turbidity", 0.25)),
            max_visibility_m=float(ocean.get("max_visibility_m", 25.0)),
        )

    def apply(self, rgb_uint8: np.ndarray, range_m: float) -> np.ndarray:
        """Apply Beer-Lambert attenuation + turbidity veiling to an RGB uint8 image."""
        img = rgb_uint8.astype(np.float32) / 255.0
        eff_dist = max(0.0, float(range_m)) * (1.0 + 2.0 * self.turbidity)
        beta = np.asarray(self.attenuation_coeff, dtype=np.float32)
        t = np.exp(-beta * eff_dist).reshape(1, 1, 3)
        b_inf = np.asarray(self.backscatter_color, dtype=np.float32).reshape(1, 1, 3)
        out = img * t + b_inf * (1.0 - t)
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)
