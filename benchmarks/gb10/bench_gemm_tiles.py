# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Humming tilings of the prefill trunk GEMMs (NVFP4 / MXFP8 twins) at prefill row counts."""

import json
import sys

import torch
from common import gpu_ms, heavy, weight

from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8 as tm

M = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
dev = torch.device("cuda", 0)


def twin(fp4, n, k):
    w = weight(n, k)
    if fp4:
        return tm._Fp4Twin(*tm.quantize_nvfp4_rows(w, dev), torch.bfloat16)
    q, s = tm.quantize_mxfp8_rows(w, dev)
    return tm._Mx8Twin(q, s, [n], torch.bfloat16)


CASES = {
    "gdp_in": (True, 18432, 3072), "shared_w1": (True, 4096, 3072), "shared_w2": (False, 3072, 4096),
    "gdp_out": (False, 3072, 1536), "dense_w1": (False, 12288, 3072),
}
OV = [
    {}, {"use_tma_a": False}, {"use_tma_b": False, "use_tma_bs": False},
    {"use_tma_a": False, "use_tma_as": False, "use_tma_b": False, "use_tma_bs": False},
    {"block_shape": (256, 128), "warp_shape": (64, 32), "num_stages": 3},
    {"block_shape": (128, 256), "warp_shape": (64, 32), "num_stages": 3},
    {"block_shape": (256, 128), "warp_shape": (64, 64), "num_stages": 3},
    {"block_shape": (128, 256), "warp_shape": (64, 64), "num_stages": 3},
    {"block_shape": (192, 128), "warp_shape": (96, 32), "num_stages": 3},
]
for name in sys.argv[2:] or CASES:
    fp4, n, k = CASES[name]
    t = twin(fp4, n, k)
    x = heavy((M, k))
    base = json.loads(t.tuning_config) if t.tuning_config else tm._resolve_table(t.layer_config, t.compute_config)
    big = base[-1][2]
    if name == sys.argv[2] if len(sys.argv) > 2 else True:
        print(name, json.dumps(big), flush=True)
    for ov in OV:
        c = dict(big)
        for key, v in ov.items():
            c[key] = [*v, c[key][2]] if isinstance(v, tuple) else v
        t.tuning_config = json.dumps([[0, 1 << 30, c]])
        try:
            ms = gpu_ms(lambda: t.run(x))
        except Exception as e:  # noqa: BLE001
            print(f"  {name} {ov}: {type(e).__name__} {str(e)[:160]}", flush=True)
            continue
        print(f"  {name} M={M} {ms:7.3f} ms  {2 * M * n * k / ms / 1e9:6.1f} TFLOP/s  {ov}", flush=True)
    del t, x
