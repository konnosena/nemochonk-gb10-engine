# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
# Parts follow the arithmetic of flash-linear-attention (vllm/third_party/flash_linear_attention),
# MIT License, Copyright (c) 2023-2025, Songlin Yang, Yu Zhang;
# see LICENSES/MIT-flash-linear-attention.txt.
"""round 10: the GDP output gated RMSNorm writes o_proj's Humming MXFP8 input itself.

`o_norm(o, gate)` (RMSNormGated, group 64, norm(x * silu(z))) feeds the gdp_out MXFP8 twin, whose GEMM then runs
process_input over the bf16 rows. Here one kernel computes the same rows (FLA's layer_norm_fwd_kernel arithmetic:
the same [4, 64] one-warp tiles per group, so the same bits) and, from the twin's MIN_TOKENS rows on, writes only
process_input's MXFP8 (e4m3 + E8M0 / 32, row-major scales). Below that it writes the bf16 rows (INT4 path); the
consumer op (trunk_mx8 ml5_trunk_hq_linear) makes the same choice from the same row count.
Enabled by VLLM_ML5_GATED_HQ=1.
"""

import os

import torch

from vllm.models.mistral.mistral_large5.nvidia import trunk_fused
from vllm.models.mistral.mistral_large5.nvidia.wide_hq import HummingQAct
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

GATED_HQ = os.environ.get("VLLM_ML5_GATED_HQ", "0") == "1"
_LOGGED: list = []


@triton.jit
def _gated_rms_hq_group(X, Z, W, Y, Q, S, M, stride_x_row, stride_z_row, eps, rows, cols, row_offsets, row_mask,
                        mask, group, N: tl.constexpr, G: tl.constexpr, ROWS_PER_BLOCK: tl.constexpr,
                        STORE_Y: tl.constexpr, QUANT: tl.constexpr):
    col_offsets = cols[None, :] + group * N
    x = tl.load(X + row_offsets + col_offsets, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(Z + rows[:, None] * stride_z_row + col_offsets, mask=mask, other=0.0).to(tl.float32)
    x *= z * tl.sigmoid(z)
    xbar = tl.where(mask, x, 0.0)
    var = tl.sum(xbar * xbar, axis=1) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(W + cols + group * N).to(tl.float32)
    x_hat = x * rstd[:, None]
    y = x_hat * w[None, :]
    yb = y.to(Y.dtype.element_ty)
    if STORE_Y:
        tl.store(Y + rows[:, None] * (G * N) + col_offsets, yb, mask=mask)
    if QUANT:
        y3 = tl.reshape(yb.to(tl.float32), (ROWS_PER_BLOCK, N // 32, 32))
        raw = tl.maximum(tl.max(tl.abs(y3), axis=2) * (1.0 / 448.0), 1e-30)
        e = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) & 0x7F800000) >> 23
        mult = ((254 - e) << 23).to(tl.float32, bitcast=True)
        q = tl.maximum(tl.minimum(y3 * mult[:, :, None], 448.0), -448.0)
        q = tl.reshape(q, (ROWS_PER_BLOCK, N))
        tl.store(Q + rows[:, None] * (G * N) + col_offsets, q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
                 mask=mask)
        sg = tl.arange(0, N // 32)
        tl.store(S + rows[:, None] * (G * N // 32) + group * (N // 32) + sg[None, :], e.to(tl.uint8),
                 mask=row_mask)


@triton.jit
def _gated_rms_hq_kernel(
    X, Z, W, Y, Q, S, M, stride_x_row, stride_z_row, eps,
    N: tl.constexpr, G: tl.constexpr, ROWS_PER_BLOCK: tl.constexpr, STORE_Y: tl.constexpr, QUANT: tl.constexpr,
    GROUP_GRID: tl.constexpr = False,
):
    # Per group: layer_norm_fwd_kernel with HAS_Z, not NORM_BEFORE_GATE, IS_RMS_NORM, silu, BLOCK_N = N.
    # round 12: GROUP_GRID -> one program per (row block, group) instead of a loop over the groups (same per-group
    # arithmetic, so the same bits): decode batches have only 1..8 row blocks.
    row_start = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK
    rows = row_start + tl.arange(0, ROWS_PER_BLOCK)
    cols = tl.arange(0, N)
    row_offsets = rows[:, None] * stride_x_row
    row_mask = rows[:, None] < M
    col_mask = cols[None, :] < N
    mask = row_mask & col_mask
    if GROUP_GRID:
        _gated_rms_hq_group(X, Z, W, Y, Q, S, M, stride_x_row, stride_z_row, eps, rows, cols, row_offsets, row_mask,
                            mask, tl.program_id(1), N, G, ROWS_PER_BLOCK, STORE_Y, QUANT)
    else:
        for group in tl.static_range(G):
            _gated_rms_hq_group(X, Z, W, Y, Q, S, M, stride_x_row, stride_z_row, eps, rows, cols, row_offsets,
                                row_mask, mask, group, N, G, ROWS_PER_BLOCK, STORE_Y, QUANT)


# round 12: VLLM_ML5_GATED_GRID=1 (default) -> decode launches (bf16 output, fewer than 48 row blocks) use the group grid
GATED_GRID = os.environ.get("VLLM_ML5_GATED_GRID", "1") == "1"


def _rows_per_block(m: int) -> int:
    # = FLA calc_rows_per_block(M * ngroups) for the shapes here (>= 13 rows -> 4)
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import calc_rows_per_block

    return calc_rows_per_block(m, torch.device("cuda", torch.cuda.current_device()))


def _gated_hq_fake(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int,
                   min_rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t, n = x.shape
    return (x.new_empty((t, n)), x.new_empty((t, n), dtype=torch.float8_e4m3fn),
            x.new_empty((t, n // 32), dtype=torch.uint8))


def _gated_hq(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int,
              min_rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y, q, s = _gated_hq_fake(x, z, weight, eps, group_size, min_rows)
    t, n = x.shape
    if t == 0:
        return y, q, s
    if (normed := trunk_fused.take_normed(x)) is not None:
        return y, *normed
    quant = t >= min_rows
    if quant and not _LOGGED:
        _LOGGED.append(1)
        from vllm.logger import init_logger

        init_logger(__name__).info("VLLM_ML5_GATED_HQ: gated norm -> MXFP8 o_proj input (%d rows)", t)
    rpb = _rows_per_block(t * (n // group_size))
    nb = triton.cdiv(t, rpb)
    gg = GATED_GRID and nb < 48 and not quant  # decode rows only: prefill (quant) keeps the loop (same bits)
    _gated_rms_hq_kernel[(nb, n // group_size if gg else 1)](
        x, z, weight, y, q, s, t, x.stride(0), z.stride(0), eps,
        N=group_size, G=n // group_size, ROWS_PER_BLOCK=rpb, STORE_Y=not quant, QUANT=quant, GROUP_GRID=gg,
        num_warps=min(max(group_size // 256, 1), 8),
    )
    return y, q, s


direct_register_custom_op(op_name="ml5_gated_rms_hq", op_func=_gated_hq, fake_impl=_gated_hq_fake)


def takes_mxfp8(norm, o_proj) -> bool:
    """Whether o_norm may write o_proj's MXFP8 input: o_proj opted in (mode 2, an MXFP8 twin) and the norm is the known one."""
    mode, min_rows = getattr(o_proj, "_ml5_hq", (0, 0))
    return (
        GATED_HQ
        and mode == 2
        and min_rows > 0
        and norm.group_size == 64
        and not norm.norm_before_gate
        and norm.activation in ("silu", "swish")
        and norm.weight.dim() == 1
        and norm.weight.shape[0] % 64 == 0
    )


def o_norm_input(norm, x: torch.Tensor, z: torch.Tensor, o_proj):
    """o_norm(x, z), as o_proj's pre-quantized Humming input if it takes that."""
    if not (
        takes_mxfp8(norm, o_proj)
        and x.dim() == 2
        and z is not None
        and z.dim() == 2
        and x.stride(-1) == 1
        and z.stride(-1) == 1
        and x.dtype == torch.bfloat16
    ):
        return norm(x, z)
    min_rows = o_proj._ml5_hq[1]
    y, q, s = torch.ops.vllm.ml5_gated_rms_hq(x, z, norm.weight, norm.eps, 64, min_rows)
    return HummingQAct(
        data=q,
        scale=s,
        orig_dtype=x.dtype,
        orig_shape=y.shape,
        quant_key=kMxfp8Dynamic,
        normed=y,
        ts=s.new_empty((0,)),
        hq_mode=2,
        min_rows=min_rows,
    )
