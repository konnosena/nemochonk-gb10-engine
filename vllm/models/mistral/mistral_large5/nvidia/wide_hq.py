# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
# Parts follow the arithmetic of flash-linear-attention (vllm/third_party/flash_linear_attention),
# MIT License, Copyright (c) 2023-2025, Songlin Yang, Yu Zhang;
# see LICENSES/MIT-flash-linear-attention.txt.
"""round 9: the wide read + RMSNorm writes the next linear's Humming input itself.

The fused wide write + read + RMSNorm (wide_residual.py) hands bf16 rows to linears whose Humming GEMM then
runs process_input on them (one more pass over the rows). Here the same kernel also quantizes the normed bf16
rows into that linear's process_input format, bit for bit:

* mode 2, MXFP8: e4m3 [T, K] + E8M0 per 32 (uint8 [T, K / 32], row-major = int32 [T, K / 128]);
* mode 3, NVFP4 (dynamic group 16 + dynamic token): e2m1 packed [T, K / 2], e4m3 group scales
  [T, K / 16] (= int32 [T, K / 64]) and an FP32 token scale [T, 1], as Humming's two-stage process_input
  writes them (M3 group scales amax / 6, token scale from the largest, group scale = M3 / token scale).

A linear opts in through `layer._ml5_hq = (mode, min_rows)` (set when its weights are processed). Rows below
min_rows (the trunk twins' INT4 range) get the bf16 rows instead: the norm op and the consumer op make the same
choice from the same row count at run time, so no Python branch is traced on the symbolic batch size.
Enabled by VLLM_ML5_WIDE_HQ=1.

VLLM_ML5_WIDE_HQ_DSA=1 (default off): also for qkv_proj of the sparse attention blocks with an indexer, which keeps reading
the bf16 rows; its layer norm then writes the quantized input of the query projection.

VLLM_ML5_WIDE_S8=1 (default off; needs VLLM_ML5_WIDE_DEFER=1): from trunk_fused.MIN_TOKENS rows on, the residual
streams lie between two blocks as INT8 with one BF16 scale per 32 values, in the first 17/32 of the same BF16 buffer. Reads
of the block that writes use the unrounded streams. These calls run a CUDA kernel (csrc_gb10/tpf/tpf_wide.cuh) with the
arithmetic of the Triton one; only the FP32 order of the RMS sums differs.
"""

import os
from dataclasses import dataclass

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kNvfp4DynamicToken,
)
from vllm.models.mistral.mistral_large5.nvidia import trunk_fused
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op

# round 12: VLLM_ML5_NO_PDL=wide_hq,wide_res,mlp -> these Triton kernels launch without PDL
# (a PDL launch keeps its CTAs resident, waiting, next to the running GEMM)
_NO_PDL = frozenset(__import__("os").environ.get("VLLM_ML5_NO_PDL", "").split(","))

HQ = os.environ.get("VLLM_ML5_WIDE_HQ", "0") == "1"
DEFER = os.environ.get("VLLM_ML5_WIDE_DEFER", "0") == "1"
S8 = HQ and DEFER and trunk_fused.S8
DSA = HQ and os.environ.get("VLLM_ML5_WIDE_HQ_DSA", "0") == "1"
_LOGGED: list = []
_T = torch.Tensor
_HqOutputs = tuple[_T, _T, _T, _T, _T, _T, _T, _T, _T]


@dataclass(slots=True)
class HummingQAct(QuantizedActivation):
    """A linear input pre-quantized in Humming's process_input format, with the bf16 rows as the fallback."""

    normed: torch.Tensor | None = None
    ts: torch.Tensor | None = None
    hq_mode: int = 0
    min_rows: int = 0


def mode_of(linear) -> tuple[int, int]:
    if linear is None:
        return (0, 0)
    return getattr(linear, "_ml5_hq", (0, 0))


@triton.jit
def store_mx8(x, q_ptr, s_ptr, HIDDEN_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr) -> None:
    """One bf16 row as a mode 2 input at q_ptr, s_ptr."""
    groups = tl.arange(0, BLOCK_SIZE // 32)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    y = tl.reshape(x.to(tl.float32), (BLOCK_SIZE // 32, 32))
    raw = tl.maximum(tl.max(tl.abs(y), axis=1) * (1.0 / 448.0), 1e-30)
    e = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) & 0x7F800000) >> 23
    mult = ((254 - e) << 23).to(tl.float32, bitcast=True)
    q = tl.maximum(tl.minimum(y * mult[:, None], 448.0), -448.0)
    tl.store(q_ptr + offs, q.to(tl.float8e4nv, fp_downcast_rounding="rtne"), mask=offs < HIDDEN_SIZE)
    tl.store(s_ptr + groups, e.to(tl.uint8), mask=groups < HIDDEN_SIZE // 32)


@triton.jit
def rms_norm(x, weight_ptr, cols, mask, eps, HIDDEN_SIZE: tl.constexpr):
    """RMSNorm of a row, bit-identical to wide_residual._rms_norm_store."""
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = x.to(w.dtype).to(tl.float32)
    variance = tldevice.div_rn(
        tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
    )
    return (x * tldevice.rsqrt(variance + eps) * w.to(tl.float32)).to(w.dtype)


@triton.jit
def _norm_store_hq(
    mix, weight_ptr, out_ptr, q_ptr, s_ptr, t_ptr, row, cols, mask, out_row_stride, eps,
    HIDDEN_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr, STORE_NORMED: tl.constexpr, QMODE: tl.constexpr,
) -> None:
    out = rms_norm(mix, weight_ptr, cols, mask, eps, HIDDEN_SIZE)
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)
    if QMODE == 2:
        store_mx8(out, q_ptr + row * HIDDEN_SIZE, s_ptr + row * (HIDDEN_SIZE // 32), HIDDEN_SIZE, BLOCK_SIZE)
    if QMODE == 3:
        y = tl.reshape(out.to(tl.float32), (BLOCK_SIZE // 16, 16))
        raw = tl.maximum(tl.max(tl.abs(y), axis=1) * (1.0 / 6.0), 1e-30)
        m3b = (raw.to(tl.uint32, bitcast=True) + 0x000FFFFF) & 0xFFF00000
        s = m3b.to(tl.float32, bitcast=True)
        mult = tldevice.div_rn(tl.full(s.shape, 1.0, tl.float32), s)
        v = tl.reshape(y * mult[:, None], (BLOCK_SIZE // 2, 2))
        lo, hi = tl.split(v)
        code = tl.inline_asm_elementwise(
            "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $2, $1; cvt.u32.u8 $0, t; }", "=r,f,f", [lo, hi],
            dtype=tl.uint32, is_pure=True, pack=1)
        o2 = tl.arange(0, BLOCK_SIZE // 2)
        tl.store(q_ptr + row * (HIDDEN_SIZE // 2) + o2, code.to(tl.uint8), mask=o2 < HIDDEN_SIZE // 2)
        g16 = tl.arange(0, BLOCK_SIZE // 16)
        mx = tl.max(tl.where(g16 < HIDDEN_SIZE // 16, m3b, 0), axis=0)
        te = (mx & 0x7F800000).to(tl.int32) - 0x04000000
        te = tl.where((mx & 0x007F0000) > 0x00600000, te + 0x00800000, te)
        te = tl.maximum(0x00800000, tl.minimum(0x7F000000, te))
        tok = tl.where(mx == 0, 0.0, te.to(tl.float32, bitcast=True))
        tl.store(t_ptr + row, tok)
        gsc = tl.where(tok > 0.0, s / tok, 0.0)
        tl.store(s_ptr + row * (HIDDEN_SIZE // 16) + g16, gsc.to(tl.float8e4nv).to(tl.uint8, bitcast=True),
                 mask=g16 < HIDDEN_SIZE // 16)


@triton.jit(do_not_specialize=["num_tokens"])
def _wide_hq_kernel(
    streams_ptr, read_logit_ptr, weight_ptr, out_ptr, q_ptr, s_ptr, t_ptr,
    read_logit2_ptr, weight2_ptr, out2_ptr, q2_ptr, s2_ptr, t2_ptr,
    update_ptr, extra_update_ptr, write_logit_ptr, retention_logit_ptr, new_streams_ptr,
    update0_ptr, write_logit0_ptr, retention_logit0_ptr,
    num_tokens, streams_row_stride, out_row_stride, out2_row_stride, update_row_stride,
    extra_update_row_stride, update0_row_stride, eps, eps2, max_forget, max_forget0,
    NUM_STREAMS: tl.constexpr, HIDDEN_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    STORE_NORMED: tl.constexpr, QMODE: tl.constexpr, READ2: tl.constexpr, STORE_NORMED2: tl.constexpr,
    QMODE2: tl.constexpr, WRITE: tl.constexpr, EXTRA_UPDATE: tl.constexpr, launch_pdl: tl.constexpr,
) -> None:
    # Same stream write / read as wide_residual._fused_wide_read_rms_norm_kernel. WRITE: 0 none, 1 write,
    # 2 the write computed but not stored (deferred), 3 the deferred write (update0) then the write, stored.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row_ptr = streams_ptr + row * streams_row_stride
    if WRITE == 3:
        update0 = tl.load(
            update0_ptr + row * update0_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
    if WRITE:
        update = tl.load(
            update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if EXTRA_UPDATE:
            update += tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
    mix = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        if WRITE == 3:
            write0 = tl.sigmoid(tl.load(write_logit0_ptr + s)) * 2.0
            retention0 = tl.fma(
                tl.sigmoid(-tl.load(retention_logit0_ptr + s)), -max_forget0, 1.0
            )
            x = tl.fma(update0, write0, x.to(tl.float32) * retention0).to(x.dtype)
        if WRITE:
            write = tl.sigmoid(tl.load(write_logit_ptr + s)) * 2.0
            retention = tl.fma(
                tl.sigmoid(-tl.load(retention_logit_ptr + s)), -max_forget, 1.0
            )
            x = tl.fma(update, write, x.to(tl.float32) * retention).to(x.dtype)
            if WRITE != 2:
                tl.store(
                    new_streams_ptr + row * HIDDEN_SIZE * NUM_STREAMS + s * HIDDEN_SIZE + cols,
                    x,
                    mask=mask,
                )
        logit = tl.load(read_logit_ptr + s).to(tl.float32)
        factor = tldevice.div_rn(
            tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit)
        )
        mix = tl.fma(factor.to(x.dtype).to(tl.float32), x.to(tl.float32), mix)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = tldevice.div_rn(
                tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit2)
            )
            mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
    _norm_store_hq(mix, weight_ptr, out_ptr, q_ptr, s_ptr, t_ptr, row, cols, mask, out_row_stride, eps,
                   HIDDEN_SIZE, BLOCK_SIZE, STORE_NORMED, QMODE)
    if READ2:
        _norm_store_hq(mix2, weight2_ptr, out2_ptr, q2_ptr, s2_ptr, t2_ptr, row, cols, mask, out2_row_stride,
                       eps2, HIDDEN_SIZE, BLOCK_SIZE, STORE_NORMED2, QMODE2)


@triton.jit
def _norm_mx8_kernel(
    x_ptr, weight_ptr, q_ptr, s_ptr, x_row_stride, eps, HIDDEN_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr
) -> None:
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0)
    _norm_store_hq(x, weight_ptr, x_ptr, q_ptr, s_ptr, s_ptr, row, cols, mask, x_row_stride, eps,
                   HIDDEN_SIZE, BLOCK_SIZE, STORE_NORMED=False, QMODE=2)


def new_mx8(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """An empty mode 2 input with x's rows and k columns."""
    t = x.shape[0]
    return x.new_empty((t, k), dtype=torch.float8_e4m3fn), x.new_empty((t, k // 32), dtype=torch.uint8)


def norm_mx8(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm of the bf16 rows x [T, K] as a mode 2 Humming input."""
    t, k = x.shape
    q, s = new_mx8(x, k)
    _norm_mx8_kernel[(t,)](x, weight, q, s, x.stride(0), eps, HIDDEN_SIZE=k,
                           BLOCK_SIZE=triton.next_power_of_2(k), num_warps=4, enable_fp_fusion=False)
    return q, s


@triton.jit
def _layer_norm_mx8_kernel(
    x_ptr, weight_ptr, bias_ptr, q_ptr, s_ptr, x_row_stride, eps, HIDDEN_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr
) -> None:
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0)
    y = x.to(tl.float32)
    y = tl.where(mask, y - tl.sum(y, axis=0) / HIDDEN_SIZE, 0.0)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = y * tl.math.rsqrt(tl.sum(y * y, axis=0) / HIDDEN_SIZE + eps) * w + b
    store_mx8(y.to(x.dtype), q_ptr + row * HIDDEN_SIZE, s_ptr + row * (HIDDEN_SIZE // 32), HIDDEN_SIZE, BLOCK_SIZE)


def _layer_norm_mx8_impl(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    t, k = x.shape
    q, s = new_mx8(x, k)
    _layer_norm_mx8_kernel[(t,)](x, weight, bias, q, s, x.stride(0), eps, HIDDEN_SIZE=k,
                                 BLOCK_SIZE=triton.next_power_of_2(k), num_warps=4)
    return q, s


direct_register_custom_op(
    op_name="ml5_layer_norm_mx8", op_func=_layer_norm_mx8_impl, fake_impl=lambda x, weight, bias, eps: new_mx8(x, x.shape[1])
)


def layer_norm_for(linear, norm, x: torch.Tensor):
    """norm(x), a LayerNorm of bf16 rows, as the input of `linear`: quantized if it takes that for every row count."""
    if mode_of(linear) != (2, 0) or x.dim() != 2 or norm.bias is None or norm.weight.dtype != x.dtype:
        return norm(x)
    q, s = torch.ops.vllm.ml5_layer_norm_mx8(x, norm.weight, norm.bias, norm.eps)
    return HummingQAct(q, s, x.dtype, x.shape, kMxfp8Dynamic, hq_mode=2)


def _hq_outputs(streams: torch.Tensor, weight: torch.Tensor, mode: int, present: bool):
    t = streams.shape[0]
    k = weight.shape[0]
    empty = streams.new_empty((0,))
    if not present:
        return empty, empty, empty, empty
    out = streams.new_empty((t, k), dtype=weight.dtype)
    if mode == 2:
        return (out, streams.new_empty((t, k), dtype=torch.float8_e4m3fn),
                streams.new_empty((t, k // 32), dtype=torch.uint8), empty)
    if mode == 3:
        return (out, streams.new_empty((t, k // 2), dtype=torch.uint8),
                streams.new_empty((t, k // 16), dtype=torch.uint8),
                streams.new_empty((t, 1), dtype=torch.float32))
    return out, empty, empty, empty


def _wide_hq_fake(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    mode: int,
    min_rows: int,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    mode2: int,
    min_rows2: int,
    update0: torch.Tensor | None,
    write_logit0: torch.Tensor | None,
    retention_logit0: torch.Tensor | None,
    max_forget0: float,
    store_streams: bool,
    s8_in: bool,
    s8_out: bool,
    premix_in: bool = False,
    next_retention_logit: torch.Tensor | None = None,
    next_forget: float = 0.0,
    next_read_logit: torch.Tensor | None = None,
    s8_update: bool = False,
    s8_update0: bool = False,
) -> _HqOutputs:
    new_streams = (
        torch.empty_like(streams, memory_format=torch.contiguous_format)
        if update is not None and store_streams
        else streams.new_empty((0,))
    )
    return (
        new_streams,
        *_hq_outputs(streams, weight, mode, True),
        *_hq_outputs(streams, weight if weight2 is None else weight2, mode2, read_logit2 is not None),
    )


def _wide_hq(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    mode: int,
    min_rows: int,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    mode2: int,
    min_rows2: int,
    update0: torch.Tensor | None,
    write_logit0: torch.Tensor | None,
    retention_logit0: torch.Tensor | None,
    max_forget0: float,
    store_streams: bool,
    s8_in: bool,
    s8_out: bool,
    premix_in: bool = False,
    next_retention_logit: torch.Tensor | None = None,
    next_forget: float = 0.0,
    next_read_logit: torch.Tensor | None = None,
    s8_update: bool = False,
    s8_update0: bool = False,
) -> _HqOutputs:
    outputs = _wide_hq_fake(streams, update, extra_update, write_logit, retention_logit, max_forget,
                            read_logit, weight, eps, store_normed, mode, min_rows, read_logit2, weight2,
                            eps2, store_normed2, mode2, min_rows2, update0, write_logit0, retention_logit0,
                            max_forget0, store_streams, s8_in, s8_out)
    new_streams, out, q, s, ts, out2, q2, s2, ts2 = outputs
    num_tokens, width = streams.shape
    if num_tokens == 0:
        return outputs
    read2 = read_logit2 is not None
    qm = mode if num_tokens >= min_rows else 0
    qm2 = mode2 if read2 and num_tokens >= min_rows2 else 0
    # readers of the quantized rows of another linear want the normed ones below its bound
    keep = (trunk_fused.DECAY_BETA or trunk_fused.ROUTER) and num_tokens < trunk_fused.MIN_TOKENS
    sn = store_normed or qm == 0 or keep
    sn2 = read2 and (store_normed2 or qm2 == 0 or keep)
    if not read2:
        read_logit2, weight2, eps2 = read_logit, weight, eps
        out2, q2, s2, ts2 = out, q, s, ts
    hidden_size = weight.shape[0]
    num_streams = width // hidden_size
    assert streams.stride(1) == 1 and width == num_streams * hidden_size
    write = (3 if update0 is not None else 1 if store_streams else 2) if update is not None else 0
    assert update0 is None or (update is not None and store_streams)
    if update is None:
        update = streams
    if (
        S8
        and write
        and num_tokens >= trunk_fused.MIN_TOKENS
        and (num_streams, hidden_size, streams.dtype, weight.dtype) == (3, 3072, torch.bfloat16, torch.bfloat16)
    ):
        trunk_fused.wide_pass(
            streams, new_streams, write, (write_logit, retention_logit, max_forget), update, extra_update,
            None if update0 is None else (write_logit0, retention_logit0, max_forget0, update0),
            ((read_logit, weight, out, q, s, ts, eps, qm, sn),
             (read_logit2, weight2, out2, q2, s2, ts2, eps2, qm2, sn2) if read2 else None),
            s8_in, s8_out, premix_in=premix_in,
            premix=None if next_read_logit is None else (next_retention_logit, next_forget, next_read_logit),
            s8_updates=(s8_update, s8_update0))
        return outputs
    assert not (s8_in or s8_out) or num_tokens < trunk_fused.MIN_TOKENS, "INT8 streams need the CUDA kernel"
    if not _LOGGED:
        _LOGGED.append(1)
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "VLLM_ML5_WIDE_HQ: first fused norm -> Humming input (%d rows, modes %d/%d)", num_tokens, qm, qm2)
    block_size = triton.next_power_of_2(hidden_size)
    nz = lambda t: t if t.numel() else streams  # noqa: E731
    _wide_hq_kernel[(num_tokens,)](
        streams, read_logit, weight, out, nz(q), nz(s), nz(ts),
        read_logit2, weight2, nz(out2), nz(q2), nz(s2), nz(ts2),
        update, update if extra_update is None else extra_update,
        write_logit if write else read_logit,
        retention_logit if write else read_logit,
        new_streams if write in (1, 3) else streams,
        update if update0 is None else update0,
        read_logit if write_logit0 is None else write_logit0,
        read_logit if retention_logit0 is None else retention_logit0,
        num_tokens, streams.stride(0), out.stride(0), nz(out2).stride(0), update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        update.stride(0) if update0 is None else update0.stride(0),
        eps, eps2, max_forget if write else 0.0, max_forget0 if update0 is not None else 0.0,
        NUM_STREAMS=num_streams, HIDDEN_SIZE=hidden_size, BLOCK_SIZE=block_size,
        STORE_NORMED=sn, QMODE=qm, READ2=read2, STORE_NORMED2=sn2, QMODE2=qm2,
        WRITE=write, EXTRA_UPDATE=extra_update is not None,
        launch_pdl=current_platform.is_arch_support_pdl() and "wide_hq" not in _NO_PDL,
        num_warps=min(max(block_size // 256, 4), 16),
        enable_fp_fusion=False,
    )
    return outputs


direct_register_custom_op(
    op_name="ml5_wide_rms_hq",
    op_func=_wide_hq,
    fake_impl=_wide_hq_fake,
)


def wide_reads_hq(streams, reads, connection, update, extra_update, modes=None, *, pending=None,
                  store_streams=True, s8_in=False, s8_out=False, premix_in=False, next_pass=None,
                  s8_updates=(False, False)):
    """wide_residual.wide_reads with Humming-format outputs for the reads whose linear opted in.

    pending = (connection0, update0): a write whose new streams were not stored (store_streams=False on the
    earlier call); it is redone here, in the same arithmetic, before this call's write (VLLM_ML5_WIDE_DEFER).
    s8_in / s8_out: large calls find / leave the streams in the INT8 format (VLLM_ML5_WIDE_S8). next_pass = (connection,
    readout) of the next call, if that does not store the streams: large calls also leave the streams' share of its read,
    which it takes with premix_in instead of the streams. s8_updates: in large calls the update, the pending one are INT8.
    """
    if modes is None:
        modes = [mode_of(r.linear) if HQ else (0, 0) for r in reads]
    conn0, update0 = pending if pending is not None else (None, None)
    weight = reads[0].norm.weight
    args = [
        (r.readout.read_logit, r.norm.weight, r.norm.variance_epsilon, r.store_normed, m, mr)
        for r, (m, mr) in zip(reads, modes, strict=True)
    ]
    second = args[1] if len(args) == 2 else (None, None, 0.0, False, 0, 0)
    new_streams, *outputs = torch.ops.vllm.ml5_wide_rms_hq(
        streams,
        update,
        extra_update,
        connection.write_logit if connection is not None else None,
        connection.retention_logit if connection is not None else None,
        connection.max_forget if connection is not None else 0.0,
        *args[0],
        *second,
        update0,
        conn0.write_logit if conn0 is not None else None,
        conn0.retention_logit if conn0 is not None else None,
        conn0.max_forget if conn0 is not None else 0.0,
        store_streams,
        s8_in,
        s8_out,
        premix_in,
        next_pass[0].retention_logit if next_pass is not None else None,
        next_pass[0].max_forget if next_pass is not None else 0.0,
        next_pass[1].read_logit if next_pass is not None else None,
        *s8_updates,
    )
    results = []
    for i, (r, (m, mr)) in enumerate(zip(reads, modes, strict=True)):
        out, q, s, ts = outputs[4 * i: 4 * i + 4]
        if m == 0:
            results.append((out, out))
            continue
        results.append((
            out if r.store_normed else None,
            HummingQAct(
                data=q,
                scale=s,
                orig_dtype=weight.dtype,
                orig_shape=out.shape,
                quant_key=kMxfp8Dynamic if m == 2 else kNvfp4DynamicToken,
                normed=out,
                ts=ts,
                hq_mode=m,
                min_rows=mr,
            ),
        ))
    return (new_streams if connection is not None and store_streams else streams), tuple(results)
