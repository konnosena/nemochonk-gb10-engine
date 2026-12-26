# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Batch-aware routed-expert tail pruning for bandwidth-bound decode (DGX Spark).

At decode the routed-expert GEMMs read every *unique* expert touched by the batch
once (MXFP4, ~1.67 MB per matrix per expert), so the step time is proportional to
the number of unique experts.  Most unique experts at batch 1-32 are touched by a
single (token, slot) pair.  This kernel drops a (token, slot) pair iff

  * its expert is used by no other valid slot in the batch (dropping it removes a
    whole expert load), and
  * its normalized routing weight is below `tau` (weights sum to 1 per token
    before `routed_scale`), and
  * the token keeps at least `min_keep` experts.

Dropped slots get id -1 / weight 0: moe_align_block_size(ignore_invalid_experts)
skips them and moe_fused_mul_sum excludes them.  The routed sum is followed by an
RMSNorm (routed_expert_norm), so no renormalization of the kept weights is needed.

Env (opt-in):
  VLLM_ML5_MOE_PRUNE=1            enable
  VLLM_ML5_MOE_PRUNE_TAU=0.05     relative-weight threshold
  VLLM_ML5_MOE_PRUNE_MIN_KEEP=8   never keep fewer experts than this per token
  VLLM_ML5_MOE_PRUNE_MAX_TOKENS=64  only for batches up to this many tokens (decode)
"""

import os

import torch

from vllm.triton_utils import tl, triton

PRUNE_ENABLED = os.environ.get("VLLM_ML5_MOE_PRUNE", "0").lower() in ("1", "true")
PRUNE_TAU = float(os.environ.get("VLLM_ML5_MOE_PRUNE_TAU", "0.05"))
PRUNE_MIN_KEEP = int(os.environ.get("VLLM_ML5_MOE_PRUNE_MIN_KEEP", "8"))
PRUNE_MAX_TOKENS = int(os.environ.get("VLLM_ML5_MOE_PRUNE_MAX_TOKENS", "64"))
# debug: per-batch-size routing statistics, logged every 30 s by a daemon thread
PRUNE_STATS = os.environ.get("VLLM_ML5_MOE_PRUNE_STATS", "0").lower() in ("1", "true")
NSTAT = 8
_stats: torch.Tensor | None = None
# round 8: the rank of a candidate is taken among its own token's TOPK slots only (candidate flags
# through a small scratch) instead of the O(N^2) recount over the whole batch; same drops. 21.7 -> ~5 us per call at
# c16 (28 calls per decode step).
PRUNE_V2 = os.environ.get("VLLM_ML5_MOE_PRUNE_V2", "0") == "1"
_scratch: dict = {}


@triton.jit(do_not_specialize=["num_tokens", "tau"])
def _prune_tail_v2_kernel(
    ids_ptr,
    w_ptr,
    cand_ptr,
    hist_ptr,
    num_tokens,
    tau,
    routed_scale,
    TOPK: tl.constexpr,
    TOPK_P2: tl.constexpr,
    MIN_KEEP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_E: tl.constexpr = 0,
):
    n = num_tokens * TOPK
    offs = tl.arange(0, BLOCK_N)
    inb = offs < n
    ids = tl.load(ids_ptr + offs, mask=inb, other=-1)
    valid = inb & (ids >= 0)
    if BLOCK_E > 0:
        # count of valid slots per expert: histogram in global scratch (ids < BLOCK_E)
        tl.store(hist_ptr + tl.arange(0, BLOCK_E), tl.zeros((BLOCK_E,), dtype=tl.int32))
        tl.debug_barrier()
        tl.atomic_add(hist_ptr + ids, tl.full((BLOCK_N,), 1, tl.int32), mask=valid, sem="relaxed")
        tl.debug_barrier()
        cnt = tl.load(hist_ptr + ids, mask=valid, other=0, cache_modifier=".cg")
    else:
        cnt = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for c in tl.static_range(0, BLOCK_N, CHUNK):
            offs_c = c + tl.arange(0, CHUNK)
            ids_c = tl.load(ids_ptr + offs_c, mask=offs_c < n, other=-1)
            eq = (ids[:, None] == ids_c[None, :]) & (ids_c[None, :] >= 0)
            cnt += tl.sum(eq.to(tl.int32), axis=1)
    w = tl.load(w_ptr + offs, mask=valid, other=0.0)
    rel = w / routed_scale
    cand = valid & (cnt == 1) & (rel < tau)
    drop = cand
    if MIN_KEEP > 0:
        tl.store(cand_ptr + offs, cand.to(tl.int32), mask=inb)
        tl.debug_barrier()
        tok = offs // TOPK
        k = tl.arange(0, TOPK_P2)
        j = tok[:, None] * TOPK + k[None, :]
        mj = (k[None, :] < TOPK) & inb[:, None]
        cand_j = tl.load(cand_ptr + j, mask=mj, other=0, cache_modifier=".cg") != 0
        w_j = tl.load(w_ptr + j, mask=mj, other=0.0)
        smaller = (w_j < w[:, None]) | ((w_j == w[:, None]) & (j < offs[:, None]))
        rank = tl.sum((cand_j & smaller).to(tl.int32), axis=1)
        drop = cand & (rank < (TOPK - MIN_KEEP))
        tl.debug_barrier()
    tl.store(ids_ptr + offs, tl.where(drop, -1, ids), mask=inb)
    tl.store(w_ptr + offs, tl.where(drop, 0.0, w), mask=inb)


@triton.jit(do_not_specialize=["num_tokens", "tau"])
def _prune_singleton_tail_kernel(
    ids_ptr,
    w_ptr,
    num_tokens,
    tau,
    routed_scale,
    TOPK: tl.constexpr,
    MIN_KEEP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK: tl.constexpr,
    stats_ptr=None,
    STATS: tl.constexpr = False,
):
    n = num_tokens * TOPK
    offs = tl.arange(0, BLOCK_N)
    valid = offs < n
    ids = tl.load(ids_ptr + offs, mask=valid, other=-1)
    valid = valid & (ids >= 0)
    # count of valid slots sharing each slot's expert (O(N^2) in chunks; N <= 640)
    cnt = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for c in tl.static_range(0, BLOCK_N, CHUNK):
        offs_c = c + tl.arange(0, CHUNK)
        ids_c = tl.load(ids_ptr + offs_c, mask=offs_c < n, other=-1)
        eq = (ids[:, None] == ids_c[None, :]) & (ids_c[None, :] >= 0)
        cnt += tl.sum(eq.to(tl.int32), axis=1)
    w = tl.load(w_ptr + offs, mask=valid, other=0.0)
    rel = w / routed_scale
    cand = valid & (cnt == 1) & (rel < tau)
    # rank of each candidate among its token's candidates, by ascending weight
    # (ties by slot index) -> drop at most TOPK - MIN_KEEP lowest candidates.
    tok = offs // TOPK
    drop = cand
    if MIN_KEEP > 0:
        # number of candidates in the same token with smaller (weight, slot)
        rank = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for c in tl.static_range(0, BLOCK_N, CHUNK):
            offs_c = c + tl.arange(0, CHUNK)
            mask_c = offs_c < n
            ids_c = tl.load(ids_ptr + offs_c, mask=mask_c, other=-1)
            w_c = tl.load(w_ptr + offs_c, mask=mask_c, other=0.0)
            # candidate status of chunk slots needs their counts: recompute
            cnt_c = tl.zeros((CHUNK,), dtype=tl.int32)
            for d in tl.static_range(0, BLOCK_N, CHUNK):
                offs_d = d + tl.arange(0, CHUNK)
                ids_d = tl.load(ids_ptr + offs_d, mask=offs_d < n, other=-1)
                eqd = (ids_c[:, None] == ids_d[None, :]) & (ids_d[None, :] >= 0)
                cnt_c += tl.sum(eqd.to(tl.int32), axis=1)
            cand_c = mask_c & (ids_c >= 0) & (cnt_c == 1) & (w_c / routed_scale < tau)
            tok_c = offs_c // TOPK
            same = (tok[:, None] == tok_c[None, :]) & cand_c[None, :]
            smaller = (w_c[None, :] < w[:, None]) | (
                (w_c[None, :] == w[:, None]) & (offs_c[None, :] < offs[:, None])
            )
            rank += tl.sum((same & smaller).to(tl.int32), axis=1)
        drop = cand & (rank < (TOPK - MIN_KEEP))
    tl.store(ids_ptr + offs, tl.where(drop, -1, ids), mask=offs < n)
    tl.store(w_ptr + offs, tl.where(drop, 0.0, w), mask=offs < n)
    if STATS:
        row = stats_ptr + num_tokens * 8
        inv = tl.where(valid, 1.0 / tl.maximum(cnt, 1).to(tl.float32), 0.0)
        tl.atomic_add(row + 0, 1.0)
        tl.atomic_add(row + 1, tl.sum(valid.to(tl.float32), axis=0))
        tl.atomic_add(row + 2, tl.sum(inv, axis=0))
        tl.atomic_add(row + 3, tl.sum(tl.where(drop, 0.0, inv), axis=0))
        tl.atomic_add(row + 4, tl.sum(drop.to(tl.float32), axis=0))
        tl.atomic_add(row + 5, tl.sum((valid & (cnt == 1)).to(tl.float32), axis=0))
        tl.atomic_add(row + 6, tl.sum(tl.where(valid & (cnt > 8), (cnt - 1) // 8 * inv, 0.0), axis=0))


def prune_singleton_tail_(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scale: float,
    tau: float | None = None,
    min_keep: int = PRUNE_MIN_KEEP,
    num_experts: int | None = None,
) -> None:
    """In-place pruning of (topk_ids, topk_weights) [tokens, topk]."""
    num_tokens, topk = topk_ids.shape
    if num_tokens == 0:
        return
    assert topk_ids.is_contiguous() and topk_weights.is_contiguous()
    assert topk_weights.dtype == torch.float32 and topk_ids.dtype == torch.int32
    block_n = max(triton.next_power_of_2(num_tokens * topk), 64)
    global _stats
    if PRUNE_STATS and _stats is None:
        _stats = torch.zeros((PRUNE_MAX_TOKENS + 1) * NSTAT, dtype=torch.float32, device=topk_ids.device)
        _start_reporter()
    if tau is None:
        # stats-only mode (VLLM_ML5_MOE_PRUNE=0): never drop
        tau = PRUNE_TAU if PRUNE_ENABLED else -1.0
    if PRUNE_V2 and not PRUNE_STATS:
        block_e = triton.next_power_of_2(num_experts) if num_experts else 0
        key = (topk_ids.device, block_n + block_e)
        buf = _scratch.get(key)
        if buf is None:
            buf = _scratch[key] = torch.empty(block_n + max(block_e, 1), dtype=torch.int32, device=topk_ids.device)
        _prune_tail_v2_kernel[(1,)](
            topk_ids, topk_weights, buf, buf[block_n:], num_tokens, tau, routed_scale,
            TOPK=topk, TOPK_P2=triton.next_power_of_2(topk), MIN_KEEP=min_keep, BLOCK_N=block_n,
            CHUNK=64 if block_n >= 512 else min(block_n, 64), BLOCK_E=block_e, num_warps=4,
        )
        return
    _prune_singleton_tail_kernel[(1,)](
        topk_ids,
        topk_weights,
        num_tokens,
        tau,
        routed_scale,
        TOPK=topk,
        MIN_KEEP=min_keep,
        BLOCK_N=block_n,
        CHUNK=64 if block_n >= 512 else min(block_n, 64),
        stats_ptr=_stats,
        STATS=PRUNE_STATS,
        num_warps=8,
    )


def _start_reporter() -> None:
    import threading
    import time

    from vllm.logger import init_logger

    log = init_logger(__name__)

    def loop():
        while True:
            time.sleep(30)
            st = _stats.view(-1, NSTAT).cpu()
            for b in range(st.shape[0]):
                c = float(st[b, 0])
                if c < 1:
                    continue
                log.info(
                    "moe_prune_stats B=%d calls=%d slots=%.1f uniq=%.1f uniq_after=%.1f "
                    "dropped=%.2f singleton_slots=%.1f extra_block_reads(bm8)=%.2f",
                    b, int(c), st[b, 1] / c, st[b, 2] / c, st[b, 3] / c, st[b, 4] / c,
                    st[b, 5] / c, st[b, 6] / c,
                )

    threading.Thread(target=loop, daemon=True).start()


def prune_reference(topk_weights, topk_ids, routed_scale, tau, min_keep):
    ids = topk_ids.clone()
    w = topk_weights.clone()
    flat = ids.reshape(-1)
    valid = flat >= 0
    cnt = torch.zeros(int(flat.max().item()) + 2, dtype=torch.int64, device=ids.device)
    cnt.index_add_(0, flat[valid].long(), torch.ones_like(flat[valid], dtype=torch.int64))
    T, K = ids.shape
    for t in range(T):
        cands = []
        for k in range(K):
            e = int(ids[t, k])
            if e >= 0 and int(cnt[e]) == 1 and float(w[t, k]) / routed_scale < tau:
                cands.append((float(w[t, k]), k))
        cands.sort()
        for wv, k in cands[: K - min_keep]:
            ids[t, k] = -1
            w[t, k] = 0.0
    return w, ids
