# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Prefill helpers for the 3-tap MTP drafter (round 11).

unit_rms_into(x, out): out = bf16(x * rsqrt(mean(x^2) + eps)) per row in one kernel (fp32 math, as the torch
sequence x.float() -> pow -> mean -> rsqrt -> mul -> .to(bf16) used for the target taps; only the fp32 summation
order differs).
fc3_input(taps, h): the fc_3tap input row [tap3 | tap21 | unit_rms(h)] (bf16, [n, 3 * hidden]) in one kernel,
instead of the fp32 norm ops + torch.cat.
fc3_input_mx8 / eagle_input_mx8 (VLLM_ML5_MTP_HQ): the rows of fc3_input and [norm_e(embeds) | norm_h(h)] as the MXFP8
input of the next GEMM (wide_hq mode 2), with no bf16 copy. The norms round once here, the RMSNorm layer twice.
"""

import torch

from vllm.models.mistral.mistral_large5.nvidia.wide_hq import new_mx8, rms_norm, store_mx8
from vllm.triton_utils import tl, triton


@triton.jit
def _unit_rms_kernel(x_ptr, sx, o_ptr, so, D: tl.constexpr, BD: tl.constexpr, eps):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BD)
    m = c < D
    x = tl.load(x_ptr + r * sx + c, mask=m, other=0.0).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, 0) / D + eps)
    tl.store(o_ptr + r * so + c, (x * inv).to(o_ptr.dtype.element_ty), mask=m)


def unit_rms_into(x: torch.Tensor, out: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    n, d = x.shape
    assert out.shape[0] >= n and out.shape[-1] == d and x.stride(1) == 1 and out.stride(-1) == 1
    if n:
        _unit_rms_kernel[(n,)](x, x.stride(0), out, out.stride(0), D=d, BD=triton.next_power_of_2(d), eps=eps,
                               num_warps=8)
    return out


@triton.jit
def _fc3_input_kernel(t_ptr, st, h_ptr, sh, o_ptr, so, D: tl.constexpr, BD: tl.constexpr, eps):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BD)
    m = c < D
    t0 = tl.load(t_ptr + r * st + c, mask=m, other=0.0)
    t1 = tl.load(t_ptr + r * st + D + c, mask=m, other=0.0)
    tl.store(o_ptr + r * so + c, t0, mask=m)
    tl.store(o_ptr + r * so + D + c, t1, mask=m)
    x = tl.load(h_ptr + r * sh + c, mask=m, other=0.0).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, 0) / D + eps)
    tl.store(o_ptr + r * so + 2 * D + c, (x * inv).to(o_ptr.dtype.element_ty), mask=m)


def fc3_input(taps: torch.Tensor, h: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """taps [n, 2, D] (or [n, 2 * D]) unit-RMS target taps, h [n, D] -> [n, 3 * D] fc_3tap input."""
    n, d = h.shape
    t = taps.reshape(taps.shape[0], -1)
    assert t.shape[1] == 2 * d and t.stride(1) == 1 and h.stride(1) == 1
    out = torch.empty(n, 3 * d, dtype=h.dtype, device=h.device)
    if n:
        _fc3_input_kernel[(n,)](t, t.stride(0), h, h.stride(0), out, out.stride(0), D=d,
                                BD=triton.next_power_of_2(d), eps=eps, num_warps=8)
    return out


@triton.jit
def _fc3_input_mx8_kernel(t_ptr, st, h_ptr, sh, q_ptr, s_ptr, D: tl.constexpr, BD: tl.constexpr, eps):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BD)
    m = c < D
    q_ptr += r * 3 * D
    s_ptr += r * (3 * D // 32)
    store_mx8(tl.load(t_ptr + r * st + c, mask=m, other=0.0), q_ptr, s_ptr, D, BD)
    store_mx8(tl.load(t_ptr + r * st + D + c, mask=m, other=0.0), q_ptr + D, s_ptr + D // 32, D, BD)
    h = tl.load(h_ptr + r * sh + c, mask=m, other=0.0)
    x = h.to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, 0) / D + eps)
    store_mx8((x * inv).to(h.dtype), q_ptr + 2 * D, s_ptr + 2 * (D // 32), D, BD)


def fc3_input_mx8(taps: torch.Tensor, h: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    n, d = h.shape
    t = taps.reshape(taps.shape[0], -1)
    assert t.shape[1] == 2 * d and t.stride(1) == 1 and h.stride(1) == 1
    q, s = new_mx8(h, 3 * d)
    _fc3_input_mx8_kernel[(n,)](t, t.stride(0), h, h.stride(0), q, s, D=d, BD=triton.next_power_of_2(d), eps=eps,
                                num_warps=8)
    return q, s


@triton.jit
def _eagle_input_mx8_kernel(
    e_ptr, se, we_ptr, eps_e, h_ptr, sh, wh_ptr, eps_h, q_ptr, s_ptr, D: tl.constexpr, BD: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BD)
    m = c < D
    q_ptr += r * 2 * D
    s_ptr += r * (2 * D // 32)
    e = rms_norm(tl.load(e_ptr + r * se + c, mask=m, other=0.0), we_ptr, c, m, eps_e, D)
    store_mx8(e, q_ptr, s_ptr, D, BD)
    h = rms_norm(tl.load(h_ptr + r * sh + c, mask=m, other=0.0), wh_ptr, c, m, eps_h, D)
    store_mx8(h, q_ptr + D, s_ptr + D // 32, D, BD)


def eagle_input_mx8(embeds: torch.Tensor, norm_e, h: torch.Tensor, norm_h) -> tuple[torch.Tensor, torch.Tensor]:
    n, d = h.shape
    q, s = new_mx8(h, 2 * d)
    _eagle_input_mx8_kernel[(n,)](
        embeds, embeds.stride(0), norm_e.weight, norm_e.variance_epsilon, h, h.stride(0), norm_h.weight,
        norm_h.variance_epsilon, q, s, D=d, BD=triton.next_power_of_2(d), num_warps=8, enable_fp_fusion=False)
    return q, s
