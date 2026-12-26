# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Small-M GEMV : out[M, N] = x[M, K] @ w[N, K]^T for M <= 16, fp32 accumulation.

Used for the GDP decay/beta projection (bf16 weight, N = 96) and the MoE router (fp32 weight, N = 512) on GB10,
where cuBLAS picks a 16x16 wmma GEMM (~22 us for the 0.6 MB decay/beta weight at M = 3) or gemmSN (~38 us for the
6.3 MB router weight at M = 3). One program per BN weight rows (and BM token rows); K is a compile-time constant
and the K loop is unrolled so that all loads of a program are in flight together. Deterministic (no split-K
atomics); only the fp32 summation order differs from cuBLAS.
"""

import os

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _small_gemv_kernel(x_ptr, w_ptr, o_ptr, M, N, sxm, swn, som,
                       K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BK):
        kk = k0 + rk
        x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn[:, None] * swn + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < K), other=0.0)
        acc += tl.sum(x.to(tl.float32)[:, None, :] * w.to(tl.float32)[None, :, :], axis=2)
    tl.store(o_ptr + rm[:, None] * som + rn[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


# (BN, BK, num_warps) by weight element size; SMALL_GEMV_CFG="bn,bk,warps" overrides (tuning)
_CFG_ENV = os.environ.get("SMALL_GEMV_CFG", "")


def small_gemv(x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype, cfg: tuple | None = None) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    if x.stride(1) != 1:
        x = x.contiguous()
    assert w.stride(1) == 1
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    bm = 1 if m == 1 else (2 if m == 2 else (4 if m <= 4 else 8))
    if cfg is None and _CFG_ENV:
        cfg = tuple(int(v) for v in _CFG_ENV.split(","))
    if cfg is None:
        cfg = (1, 1024, 4) if w.element_size() == 2 else (2, 1024, 4)
    bn, bk, nw = cfg
    if bm >= 4:
        bk = min(bk, 512)
    if bm >= 8:
        bk = min(bk, 256)
    _small_gemv_kernel[(triton.cdiv(n, bn), triton.cdiv(m, bm))](
        x, w, out, m, n, x.stride(0), w.stride(0), out.stride(0), K=k, BM=bm, BN=bn, BK=bk, num_warps=nw)
    return out


# round 12: router GEMV for 5..ROUTER_SPLIT_MAX_M rows (fp32 weight [E, K], bf16 rows): cuBLAS picks
# gemmSN / a 128x32 SIMT SGEMM there (49 us at 16 rows, 77 us at 32 rows in the decode graph for the 6.3 MB weight,
# bound 27 us). One pass over the weight for all rows: program (BN experts, K split) -> fp32 partials [SPLIT, M, E],
# then a fixed-order sum over the splits (deterministic; only the fp32 summation order differs from cuBLAS).
@triton.jit
def _router_split_kernel(x_ptr, w_ptr, p_ptr, M, N, sxm, swn, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                         BK: tl.constexpr, SPLIT: tl.constexpr):
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    KS: tl.constexpr = K // SPLIT
    for k0 in tl.static_range(0, KS, BK):
        kk = ps * KS + k0 + rk
        x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=rm[:, None] < M, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + rn[:, None] * swn + kk[None, :]).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    tl.store(p_ptr + (ps * M + rm[:, None]) * N + rn[None, :], acc, mask=rm[:, None] < M)


@triton.jit
def _router_sum_kernel(p_ptr, o_ptr, MN, SPLIT: tl.constexpr, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.zeros((B,), dtype=tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(p_ptr + s * MN + o, mask=o < MN, other=0.0)
    tl.store(o_ptr + o, acc, mask=o < MN)


ROUTER_SPLIT_MAX_M = int(os.environ.get("VLLM_ML5_ROUTER_SPLIT_MAX_M", "0"))
# (BN, BK, SPLIT, num_warps) for <= 8 / <= 16 / <= 32 rows; VLLM_ML5_ROUTER_SPLIT_CFG="bn,bk,split,warps" overrides
_ROUTER_SPLIT_CFG = {8: (4, 64, 4, 4), 16: (4, 64, 4, 4), 32: (2, 64, 4, 4)}
_RS_ENV = os.environ.get("VLLM_ML5_ROUTER_SPLIT_CFG", "")


def router_gemv_split(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    if x.stride(1) != 1:
        x = x.contiguous()
    bm = triton.next_power_of_2(m)
    bn, bk, split, nw = (tuple(int(v) for v in _RS_ENV.split(",")) if _RS_ENV else
                         _ROUTER_SPLIT_CFG[8 if bm <= 8 else (16 if bm <= 16 else 32)])
    assert n % bn == 0 and k % (split * bk) == 0 and w.stride(1) == 1
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if split == 1:
        _router_split_kernel[(n // bn, 1)](x, w, out, m, n, x.stride(0), w.stride(0), K=k, BM=bm, BN=bn, BK=bk,
                                           SPLIT=1, num_warps=nw)
        return out
    part = torch.empty((split, m, n), dtype=torch.float32, device=x.device)
    _router_split_kernel[(n // bn, split)](x, w, part, m, n, x.stride(0), w.stride(0), K=k, BM=bm, BN=bn, BK=bk,
                                           SPLIT=split, num_warps=nw)
    _router_sum_kernel[(triton.cdiv(m * n, 1024),)](part, out, m * n, SPLIT=split, B=1024, num_warps=4)
    return out


# round 12: bf16 router weight (gate_linear VLLM_ML5_ROUTER_BF16; exact bf16 values, fp32 products and accumulation).
# kind 0: the split-K FMA kernel above (few rows); kind 1: tensor-core dot over [BM >= 16, BK] x [BK, BN] tiles with fp32
# accumulation (8..32 rows: the FMA kernel's small BN re-reads the rows from L2 per expert pair and its 3-D reduce is
# slow there). Table: rows bucket -> (kind, BN, BK, SPLIT, num_warps); VLLM_ML5_ROUTER_BF16_CFG="16=1,32,64,4,4;..."
@triton.jit
def _router_dot_kernel(x_ptr, w_ptr, p_ptr, M, N, sxm, swn, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr, SPLIT: tl.constexpr):
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    KS: tl.constexpr = K // SPLIT
    for k0 in tl.static_range(0, KS, BK):
        kk = ps * KS + k0 + rk
        x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=rm[:, None] < M, other=0.0)
        w = tl.load(w_ptr + rn[None, :] * swn + kk[:, None])
        acc = tl.dot(x, w, acc)
    tl.store(p_ptr + (ps * M + rm[:, None]) * N + rn[None, :], acc, mask=rm[:, None] < M)


# bench/t_router_bf16.py (28 distinct weights, CUDA graph, us per call; bound 13.4): M=1 15.9 (fp32 small_gemv 27.6),
# M=3 16.7 (28.1), M=8 15.9 (cuBLAS fp32 44.7), M=16 15.9 (41.3), M=32 16.9 (63.7); max abs diff vs fp32 cuBLAS <= 2.4e-6
_ROUTER_BF16_CFG = {1: (0, 2, 512, 2, 2), 2: (0, 2, 512, 2, 2), 4: (0, 2, 512, 2, 2), 8: (1, 32, 128, 8, 4),
                    16: (1, 32, 256, 4, 4), 32: (1, 16, 128, 8, 4)}
for _kv in os.environ.get("VLLM_ML5_ROUTER_BF16_CFG", "").split(";"):
    if "=" in _kv:
        _ROUTER_BF16_CFG[int(_kv.split("=")[0])] = tuple(int(v) for v in _kv.split("=")[1].split(","))


def router_gemv_bf16(x: torch.Tensor, w: torch.Tensor, cfg: tuple | None = None) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    if x.stride(1) != 1:
        x = x.contiguous()
    bm = triton.next_power_of_2(m)
    kind, bn, bk, split, nw = cfg or _ROUTER_BF16_CFG[bm]
    kern = _router_dot_kernel if kind == 1 else _router_split_kernel
    if kind == 1:
        bm = max(bm, 16)
    assert n % bn == 0 and k % (split * bk) == 0 and w.stride(1) == 1
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if split == 1:
        kern[(n // bn, 1)](x, w, out, m, n, x.stride(0), w.stride(0), K=k, BM=bm, BN=bn, BK=bk, SPLIT=1, num_warps=nw)
        return out
    part = torch.empty((split, m, n), dtype=torch.float32, device=x.device)
    kern[(n // bn, split)](x, w, part, m, n, x.stride(0), w.stride(0), K=k, BM=bm, BN=bn, BK=bk, SPLIT=split,
                           num_warps=nw)
    _router_sum_kernel[(triton.cdiv(m * n, 1024),)](part, out, m * n, SPLIT=split, B=1024, num_warps=4)
    return out
