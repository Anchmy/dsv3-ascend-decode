import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
M, N, K = 1, 16, 16


def bf16_round(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return (rounded >> 16).astype(np.uint16)


def bf16_to_float(x):
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


if sys.argv[1] == "gen":
    rng = np.random.default_rng(7)
    a = bf16_round(rng.normal(0, 0.5, (M, K)).astype(np.float32))
    b = bf16_round(rng.normal(0, 0.5, (K, N)).astype(np.float32))
    (root / "input").mkdir(exist_ok=True)
    (root / "output").mkdir(exist_ok=True)
    a.tofile(root / "input/x1_gm.bin")
    b.tofile(root / "input/x2_gm.bin")
    np.save(root / "input/a.npy", bf16_to_float(a))
    np.save(root / "input/b.npy", bf16_to_float(b))
    print("generated BF16", a.shape, b.shape)
else:
    a = np.load(root / "input/a.npy")
    b = np.load(root / "input/b.npy")
    c = np.fromfile(root / "output/output.bin", dtype=np.float32).reshape(M, N)
    want = a.astype(np.float32) @ b.astype(np.float32)
    err = np.max(np.abs(c - want))
    print("BF16_MATMUL", "shape", c.shape, "maxerr", float(err),
          "c0", float(c[0, 0]), "want0", float(want[0, 0]))
    if err >= 0.05:
        raise SystemExit(1)
