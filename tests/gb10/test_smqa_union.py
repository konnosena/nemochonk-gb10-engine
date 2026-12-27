# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Sparse MQA prefill for groups of 6 queries (csrc_gb10/smqa) against the per-query kernel.

Needs a family-120 GPU and the library built for it (ARCH=120a csrc_gb10/build.sh smqa).
"""

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa_union
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import write_fp8_rows
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import triton_sparse_mqa_fp8_fwd
from vllm.v1.attention.backends.mla.sparse_utils import triton_convert_req_index_to_global_index

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="needs a family-120 GPU",
)

PAGE, STRIDE, TOPK, SCALE = 192, 448, 2048, 1 / 16  # other layers' rows lie between the pages


def selection(history: int, pool: int, i: int) -> torch.Tensor:
    """An unordered top-k row over the positions below history: half of it from a pool that the neighbours share. Pool 0:
    nothing shared, and every third query jumps from the first 32 positions to the latest."""
    ix = torch.cat([torch.randperm(min(pool, history)), torch.randperm(history)])[: min(TOPK, history)].unique()
    if pool == 0 and i % 3 == 0:
        ix = torch.cat([torch.arange(32), torch.arange(history - TOPK + 32, history)])
    row = torch.full((TOPK,), -1, dtype=torch.int32)
    row[: len(ix)] = ix[torch.randperm(len(ix))].int()
    return row


@pytest.mark.parametrize(
    "requests",
    [
        [(6, 3000, 2048)] * 2,  # (queries, history before them, pool of shared positions): full groups
        [(65, 40000, 1200)],  # half shared, and a last group of 5
        [(18, 12000, 0)],  # a query's next tile is further away than the batches kept in shared memory
        [(12, 150000, 1)],  # nothing shared; more positions than one pass of the plan holds
        [(3, 0, 1), (18, 0, 1), (11, 700, 300), (1, 5000, 9)],  # short histories, requests that meet inside a group
    ],
)
def test_matches_per_query_kernel(requests):
    torch.manual_seed(len(requests))
    topk = torch.stack([selection(h + i + 1, pool, i) for n, h, pool in requests for i in range(n)]).cuda()
    req = torch.tensor([r for r, (n, _, _) in enumerate(requests) for _ in range(n)], dtype=torch.int32).cuda()
    pages = [-(-(n + h) // PAGE) for n, h, _ in requests]
    table = torch.zeros((len(requests), max(pages)), dtype=torch.int32)
    order = torch.randperm(sum(pages)).int().split(pages)
    for t, o in zip(table, order):
        t[: len(o)] = o
    cache = torch.zeros((sum(pages), STRIDE, 528), dtype=torch.uint8, device="cuda")
    kv = torch.randn(sum(pages) * PAGE, 512, device="cuda") * torch.rand(sum(pages) * PAGE, 1, device="cuda").exp2()
    slots = torch.arange(sum(pages) * PAGE, device="cuda")
    write_fp8_rows(kv[:, :256].bfloat16(), kv[:, 256:].bfloat16(), cache[:, :PAGE], slots)
    rows, table = cache.view(-1, 528), table.cuda()
    q = (torch.randn(len(req), 16, 256, device="cuda") * 3).bfloat16()

    ix, count = triton_convert_req_index_to_global_index(
        req, table, topk, BLOCK_SIZE=PAGE, BLOCK_STRIDE_ROWS=STRIDE, return_valid_counts=True)
    want, _, _ = triton_sparse_mqa_fp8_fwd(q, rows[:, None], ix[:, None], SCALE, None, count)
    got = torch.full_like(want, float("nan"))
    scratch = torch.empty(sparse_mqa_union._lib().smqa_scratch_bytes(3), dtype=torch.uint8, device="cuda")
    sparse_mqa_union.prefill(q, rows, topk, req, table, PAGE, STRIDE, SCALE, got, scratch)
    err = (got.float() - want.float()).norm(dim=-1) / want.float().norm(dim=-1)
    assert err.max() < 6e-3  # BF16 rounding of both results and of the per-query kernel's p
