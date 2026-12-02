"""Weight tensors in the layout the emulator expects.

``fast`` returns broadcast views of a single scalar. They carry the right
``.shape`` and ``.size`` -- which is all the byte model needs -- while costing
O(1) memory, so the 671 B-parameter configuration can be swept on a laptop.
"""

from __future__ import annotations

import numpy as np

from .arch import ModelConfig, init_weights, weight_shapes


def build_weights(cfg: ModelConfig, weight_dtype: str = "bf16", seed: int = 0,
                  fast: bool = False) -> dict[str, np.ndarray]:
    shapes = weight_shapes(cfg)
    if fast:
        return {n: np.broadcast_to(np.zeros(1, np.float32), s) for n, s in shapes.items()}
    raw = init_weights(cfg, seed=seed)
    from seasim.dtypes import bf16_round, cast

    out = {}
    for name, arr in raw.items():
        if name.endswith("_norm") or weight_dtype == "fp32":
            out[name] = arr.astype(np.float32)
        elif weight_dtype == "bf16":
            out[name] = cast(bf16_round(arr), "bf16")
        else:
            out[name] = arr.astype(np.float32)
    return out
