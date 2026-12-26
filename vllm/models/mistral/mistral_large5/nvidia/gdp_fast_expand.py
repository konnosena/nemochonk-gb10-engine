# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
# Parts follow the arithmetic of flash-linear-attention (vllm/third_party/flash_linear_attention),
# MIT License, Copyright (c) 2023-2025, Songlin Yang, Yu Zhang;
# see LICENSES/MIT-flash-linear-attention.txt.
"""Fused Householder expansion + q/k L2 norm for the GDP prefill (dev).

VLLM_ML5_GDP_FAST_EXPAND=1 (default off). The FLA prefill path of `gated_delta_net_prefill` expands each token
into num_householder (3) delta-rule steps: a zero-filled q of 3x size with q in the last step, k / v transposed
into step-major order, and then (use_qk_l2norm_in_kernel=True) FLA L2-normalizes the expanded q and k into new
tensors. That is a fill, two strided copies and two L2-norm passes over 3x-sized tensors per GDP layer.

Here one kernel reads q (strided view of the conv output), L2-normalizes it and writes the expanded q (zeros in
the first steps), and one kernel reads k, L2-normalizes it and writes it in step-major order. FLA then runs with
use_qk_l2norm_in_kernel=False. The normalization is the arithmetic of FLA's l2norm_fwd_kernel2 (fp32 sum of
squares over a [32, 128] tile with 4 warps, rsqrt(sum + 1e-6), multiply, round to bf16 on store), applied to the
same rows, so the result is meant to be bit-identical (checked by bench/test_gdp_expand.py); zero rows of the
expanded q stay exactly zero (0 * rsqrt(eps) = 0).
"""

import os

import torch

from vllm.triton_utils import tl, triton

ENABLED = os.environ.get("VLLM_ML5_GDP_FAST_EXPAND", "0").lower() in ("1", "true")
_MBLOCK = 32  # = l2norm._L2NORM_MBLOCK
_EPS = 1e-6  # = l2norm_fwd default


@triton.jit
def _l2n_expand_q_kernel(X, Y, M, sx, eps, H: tl.constexpr, NH: tl.constexpr, N: tl.constexpr,
                         BD: tl.constexpr, MBLOCK: tl.constexpr):
    """rows r = t*H + h of q [T, H, N] (row stride sx) -> Y[(t*NH + NH-1)*H + h] = l2norm(q[t, h]),
    Y[(t*NH + j)*H + h] = 0 for j < NH-1 (Y = [T*NH, H, N] contiguous)."""
    xoffset = tl.program_id(0) * MBLOCK
    row_idx = xoffset + tl.arange(0, MBLOCK)[:, None]
    xmask = row_idx < M
    rindex = tl.arange(0, BD)[None, :]
    cmask = rindex < N
    mask = xmask & cmask
    t = (row_idx // H).to(tl.int64)
    h = row_idx % H
    xs = tl.load(X + (rindex + t * sx + h * N), mask, other=0.0).to(tl.float32)
    square = tl.broadcast_to(xs * xs, [MBLOCK, BD])
    square_sum = tl.sum(tl.where(xmask, square, 0), 1)[:, None]
    rsqrt = tl.rsqrt(square_sum + eps)
    base = t * (NH * H) + h
    zero = tl.zeros([MBLOCK, BD], dtype=Y.dtype.element_ty)
    for j in tl.static_range(NH - 1):
        tl.store(Y + (rindex + (base + j * H) * N), zero, mask)
    tl.store(Y + (rindex + (base + (NH - 1) * H) * N), xs * rsqrt, mask)


@triton.jit
def _l2n_expand_k_kernel(X, Y, M, sx, eps, H: tl.constexpr, NH: tl.constexpr, N: tl.constexpr,
                         BD: tl.constexpr, MBLOCK: tl.constexpr):
    """rows r = (t*H + h)*NH + j of k [T, H, NH, N] (row stride sx) -> Y[(t*NH + j)*H + h] = l2norm(k[t, h, j])."""
    xoffset = tl.program_id(0) * MBLOCK
    row_idx = xoffset + tl.arange(0, MBLOCK)[:, None]
    xmask = row_idx < M
    rindex = tl.arange(0, BD)[None, :]
    cmask = rindex < N
    mask = xmask & cmask
    t = (row_idx // (H * NH)).to(tl.int64)
    rem = row_idx % (H * NH)
    h = rem // NH
    j = rem % NH
    xs = tl.load(X + (rindex + t * sx + rem * N), mask, other=0.0).to(tl.float32)
    square = tl.broadcast_to(xs * xs, [MBLOCK, BD])
    square_sum = tl.sum(tl.where(xmask, square, 0), 1)[:, None]
    rsqrt = tl.rsqrt(square_sum + eps)
    tl.store(Y + (rindex + ((t * NH + j) * H + h) * N), xs * rsqrt, mask)


def supported(q: torch.Tensor, k: torch.Tensor) -> bool:
    T, H, N = q.shape
    return (
        q.dtype == k.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dim() == 4
        and k.shape[0] == T and k.shape[1] == H and k.shape[3] == N
        and q.stride(2) == 1 and q.stride(1) == N
        and k.stride(3) == 1 and k.stride(2) == N and k.stride(1) == k.shape[2] * N
        and N == triton.next_power_of_2(N) and N <= 512
    )


def l2n_expand_qk(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q [T, H, N], k [T, H, NH, N] (strided rows) -> normalized, expanded [1, T*NH, H, N] q and k."""
    T, H, N = q.shape
    NH = k.shape[2]
    qe = q.new_empty((T * NH, H, N))
    ke = k.new_empty((T * NH, H, N))
    if T:
        mq = T * H
        _l2n_expand_q_kernel[(triton.cdiv(mq, _MBLOCK),)](
            q, qe, mq, q.stride(0), _EPS, H=H, NH=NH, N=N, BD=N, MBLOCK=_MBLOCK, num_warps=4)
        mk = T * H * NH
        _l2n_expand_k_kernel[(triton.cdiv(mk, _MBLOCK),)](
            k, ke, mk, k.stride(0), _EPS, H=H, NH=NH, N=N, BD=N, MBLOCK=_MBLOCK, num_warps=4)
    return qe.unsqueeze(0), ke.unsqueeze(0)
