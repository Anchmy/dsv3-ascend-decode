"""Hardware description of the target device and the derived timing constants."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .dtypes import BITS


@dataclass(frozen=True)
class Hardware:
    name: str = "Ascend910B4"
    ai_cores: int = 20
    clock_ghz: float = 1.8
    hbm_tbps_peak: float = 1.6
    hbm_efficiency: float = 0.82
    l2_mb: float = 192.0
    l1_kb: int = 512
    l0a_kb: int = 64
    l0b_kb: int = 64
    l0c_kb: int = 128
    ub_kb: int = 192
    cube_mac_per_cycle: int = 4096
    vector_lanes_fp32: int = 128
    launch_overhead_us: float = 3.0
    dtype_bits: dict = field(default_factory=lambda: dict(BITS))

    # -- derived -----------------------------------------------------------
    @property
    def hbm_bytes_per_s(self) -> float:
        return self.hbm_tbps_peak * 1e12 * self.hbm_efficiency

    @property
    def peak_flops_fp16(self) -> float:
        return self.ai_cores * self.clock_ghz * 1e9 * 2 * self.cube_mac_per_cycle

    @property
    def l1_bytes(self) -> int:
        return self.l1_kb * 1024

    @property
    def l0c_bytes(self) -> int:
        return self.l0c_kb * 1024

    @property
    def ub_bytes(self) -> int:
        return self.ub_kb * 1024

    def seconds_to_cycles(self, seconds: float) -> float:
        return seconds * self.clock_ghz * 1e9

    def with_(self, **kw) -> "Hardware":
        base = {f: getattr(self, f) for f in self.__dataclass_fields__}
        base.update(kw)
        return Hardware(**base)

    @classmethod
    def load(cls, path: str | Path) -> "Hardware":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw = {k: v for k, v in raw.items() if not k.startswith("_")}
        return cls(**raw)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "ai_cores": self.ai_cores,
            "clock_ghz": self.clock_ghz,
            "hbm_bytes_per_s": self.hbm_bytes_per_s,
            "peak_flops_fp16": self.peak_flops_fp16,
            "l1_kb": self.l1_kb,
            "l0c_kb": self.l0c_kb,
            "ub_kb": self.ub_kb,
        }
