# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified in 2026 by NemoChonk GB10 contributors for NVIDIA GB10 serving; see NOTICE.
# Includes modifications Copyright 2026 Tech2wild, licensed under the Apache License,
# Version 2.0; see NOTICE.
"""Non-gated clamped squared-ReLU feed-forward network for Mistral Large 5."""

import os

import torch
from torch import nn

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.mistral.mistral_large5.nvidia import trunk_fused
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import call_row_parallel
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op

# round 12: VLLM_ML5_NO_PDL=wide_hq,wide_res,mlp -> these Triton kernels launch without PDL
# (a PDL launch keeps its CTAs resident, waiting, next to the running GEMM)
_NO_PDL = frozenset(__import__("os").environ.get("VLLM_ML5_NO_PDL", "").split(","))


@triton.jit
def _clamped_relu2_kernel(
    x_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_elements: tl.tensor,
    clamp_scale: tl.tensor,
    inv_clamp_scale: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    clamped = clamp_scale * tldevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def _clamped_relu2(hidden_states: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Apply `relu(scale * tanh(x.float() / scale)).square().to(x.dtype)`."""
    assert hidden_states.is_contiguous(), "The kernel indexes flat offsets"
    out = torch.empty_like(hidden_states)
    num_elements = hidden_states.numel()
    if num_elements == 0:
        return out
    block_size = 1024
    _clamped_relu2_kernel[(triton.cdiv(num_elements, block_size),)](
        hidden_states,
        out,
        num_elements,
        clamp_scale,
        1.0 / clamp_scale,
        BLOCK_SIZE=block_size,
        launch_pdl=current_platform.is_arch_support_pdl() and "mlp" not in _NO_PDL,
        num_warps=4,
    )
    from vllm.models.mistral.mistral_large5.nvidia import sw2_probe as _sw2p

    if _sw2p.PROBE:
        _sw2p.probe_dense(out)
    return out


def _clamped_relu2_fake(
    hidden_states: torch.Tensor, clamp_scale: float
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="mistral_large5_clamped_relu2",
    op_func=_clamped_relu2,
    fake_impl=_clamped_relu2_fake,
)


@triton.jit
def _clamped_relu2_bf16_exact_kernel(
    x_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_elements: tl.tensor,
    clamp_scale: tl.tensor,
    inv_clamp_scale: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    clamped = (clamp_scale * tldevice.tanh(x * inv_clamp_scale)).to(tl.bfloat16).to(tl.float32)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(tl.bfloat16), mask=mask)


def _clamped_relu2_bf16_exact_into(
    hidden_states: torch.Tensor, out: torch.Tensor, clamp_scale: float
) -> None:
    assert hidden_states.is_contiguous() and out.is_contiguous()
    num_elements = hidden_states.numel()
    if num_elements == 0:
        return
    block_size = 512
    _clamped_relu2_bf16_exact_kernel[(triton.cdiv(num_elements, block_size),)](
        hidden_states,
        out,
        num_elements,
        clamp_scale,
        1.0 / clamp_scale,
        BLOCK_SIZE=block_size,
        launch_pdl=current_platform.is_arch_support_pdl() and "mlp" not in _NO_PDL,
        num_warps=4,
    )


# round 9: VLLM_ML5_RELU2_MX8=1 -> when w2 runs on its MXFP8 trunk twin (prefill-sized calls),
# the clamped relu2 kernel also quantizes its bf16 result to Humming's MXFP8 input (e4m3 + E8M0 per 32, the
# arithmetic of process_input: 2^ceil(log2(max(amax / 448, 1e-30))), RNE satfinite) and the GEMM skips
# process_input: same GEMM input bits, one kernel and the bf16 round trip less.
RELU2_MX8 = os.environ.get("VLLM_ML5_RELU2_MX8", "0") == "1"


@triton.jit
def _clamped_relu2_mx8_kernel(
    x_ptr, q_ptr, s_ptr, M, clamp_scale, inv_clamp_scale,
    K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
) -> None:
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    rmask = rows < M
    x = tl.load(x_ptr + rows[:, None] * K + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    clamped = clamp_scale * tldevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    y = (relu * relu).to(tl.bfloat16).to(tl.float32)
    y3 = tl.reshape(y, (BLOCK_M, BLOCK_K // 32, 32))
    amax = tl.max(tl.abs(y3), axis=2)
    raw = tl.maximum(amax * (1.0 / 448.0), 1e-30)
    e = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) & 0x7F800000) >> 23
    mult = ((254 - e) << 23).to(tl.float32, bitcast=True)
    q = tl.maximum(tl.minimum(y3 * mult[:, :, None], 448.0), -448.0)
    q = tl.reshape(q, (BLOCK_M, BLOCK_K))
    tl.store(q_ptr + rows[:, None] * K + cols[None, :], q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
             mask=rmask[:, None])
    g = tl.program_id(1) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    tl.store(s_ptr + rows[:, None] * (K // 32) + g[None, :], e.to(tl.uint8), mask=rmask[:, None])


def clamped_relu2_mx8(x: torch.Tensor, clamp_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """[M, K] bf16 -> (relu2 as e4m3 [M, K], E8M0 per 32 as int32 [M, K / 128]) in process_input's layout."""
    M, K = x.shape
    assert x.is_contiguous() and K % 512 == 0
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((M, K // 32), dtype=torch.uint8, device=x.device)
    BM, BK = 8, 512
    _clamped_relu2_mx8_kernel[(triton.cdiv(M, BM), K // BK)](
        x, q, s, M, clamp_scale, 1.0 / clamp_scale, K=K, BLOCK_M=BM, BLOCK_K=BK, num_warps=4)
    return q, s.view(torch.int32)


def _relu2_w2_impl(x: torch.Tensor, clamp_scale: float, key: int, n: int) -> torch.Tensor:
    from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8 as _tm

    method, layer = _tm._REGISTRY[key]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.shape[0] >= trunk_fused.MIN_TOKENS:
        if not _RELU2_MX8_LOGGED:
            _RELU2_MX8_LOGGED.append(1)
            from vllm.logger import init_logger

            init_logger(__name__).info("VLLM_ML5_RELU2_MX8: relu2 -> MXFP8 for %s (%d rows)", method._mx8_target,
                                       x2.shape[0])
        q, s = clamped_relu2_mx8(x2.contiguous(), clamp_scale)
        return method._mx8.run_q(q, s).view(*x.shape[:-1], n)
    y = _clamped_relu2(x, clamp_scale)
    return method._apply_int4(layer, y, None)


def _relu2_w2_fake(x: torch.Tensor, clamp_scale: float, key: int, n: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], n))


_RELU2_MX8_LOGGED: list = []
direct_register_custom_op(
    op_name="ml5_relu2_mx8_w2", op_func=_relu2_w2_impl, fake_impl=_relu2_w2_fake
)


def _w2_mx8_key(w2: nn.Module) -> int:
    """Registry key of w2's MXFP8 (not NVFP4) trunk twin, else -1."""
    qm = getattr(w2, "quant_method", None)
    key = getattr(qm, "_mx8_key", -1)
    if key < 0 or getattr(qm, "_fp4", False) or getattr(w2, "bias", None) is not None:
        return -1
    return key


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated MLP with tanh-clamped squared ReLU activation."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w1",
        )
        self.w2 = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.w2",
        )

    def forward(
        self, hidden_states: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        if RELU2_MX8 and self.w2.tp_size == 1:
            from vllm.models.mistral.mistral_large5.nvidia.sp_residual import _active_sp

            key = _w2_mx8_key(self.w2)
            active = _active_sp.get()
            if key >= 0 and (active is None or self.w2 not in active.fused_linears):
                n = self.w2.output_size_per_partition
                if (out := trunk_fused.w1_w2(self.w1, hidden_states, self.clamp_scale, key, n)) is not None:
                    return out
                x, _ = self.w1(hidden_states)
                return torch.ops.vllm.ml5_relu2_mx8_w2(x, self.clamp_scale, key, n)
        x, _ = self.w1(hidden_states)
        x = torch.ops.vllm.mistral_large5_clamped_relu2(x, self.clamp_scale)
        x, _ = call_row_parallel(self.w2, x)
        return x
