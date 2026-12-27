# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Decode kernel of the routed experts' down-projection (SPARSE_W2) against FP32 products of all its rows.

Needs the kernel library for the local GPU: ``ARCH=120a csrc_gb10/build.sh sw2`` (121a on GB10).
In the production container: ``pytest --noconftest tests/gb10/test_sparse_w2.py``.
"""

import pathlib

import pytest
import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as sw2

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and (pathlib.Path(sw2.__file__).parent / "sw2/_sw2_C.so").exists()),
    reason="needs a GPU and csrc_gb10/build.sh sw2",
)
E, K, N, TOPK = 24, 4096, 768, 10


@pytest.mark.parametrize("packed", [False, True], ids=["bytes", "packed"])
@pytest.mark.parametrize("tokens", [1, 3, 16, 40])
def test_weighted_sum_matches_dense_product(tokens, packed):
    g = torch.Generator("cuda").manual_seed(tokens)
    W = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8, generator=g, device="cuda")
    Sc = torch.randint(0x74, 0x7C, (E, K // 32, N), dtype=torch.uint8, generator=g, device="cuda")
    ids = torch.rand((tokens, E), generator=g, device="cuda").topk(TOPK).indices.to(torch.int32)
    ids[:, 1:].masked_fill_(torch.rand((tokens, TOPK - 1), generator=g, device="cuda") < 0.2, -1)
    w = torch.rand((tokens, TOPK), generator=g, device="cuda")
    h = torch.randn((tokens * TOPK, K), generator=g, device="cuda").abs()
    h *= torch.rand((tokens * TOPK, K), generator=g, device="cuda") < 0.15
    h[0] = 0
    h = h.to(torch.bfloat16)
    ref = torch.zeros((tokens, N), device="cuda")
    for s, e in enumerate(ids.flatten().tolist()):
        if e >= 0:
            ref[s // TOPK] += w.flatten()[s] * (h[s].float() @ sw2.dequant_kmajor(W[e], Sc[e]))
    align = moe_align_block_size(ids, sw2.ALIGN_BS, E, ignore_invalid_experts=True)
    out = torch.zeros((tokens, N), dtype=torch.bfloat16, device="cuda")
    sw2.sparse_w2_sum(h, W, sw2.pack_scales(Sc) if packed else Sc, w, ids, out, *align)
    torch.testing.assert_close(out, ref.to(torch.bfloat16), rtol=2**-7, atol=1e-5 * float(ref.abs().max()))
