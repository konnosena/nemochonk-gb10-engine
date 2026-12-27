# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
# Parts follow the arithmetic of flash-linear-attention (vllm/third_party/flash_linear_attention),
# MIT License, Copyright (c) 2023-2025, Songlin Yang, Yu Zhang;
# see LICENSES/MIT-flash-linear-attention.txt.
"""Fused GDP decode for the FLA path .

VLLM_ML5_GDP_DEC_FUSED=1 (default off). Without Cake (GB10), `MistralGDPAttention._decode` runs per GDP layer:
`compute_log_decay` and the beta sigmoid as separate torch kernels, `_expand_householder_updates` (two fills, three
strided copies), the int ops on the slots / offsets / accepted counts, FLA's `fused_recurrent_gated_delta_rule`
over num_householder expanded steps per token (storing the state after every step), and a copy of the output:
about 15 kernels per layer.

Here one kernel per (sequence, value head, value block) does all of it: it computes the log decay and the betas
with the arithmetic of the torch ops (libdevice expf / log1p, IEEE division: `-exp(A_log) * softplus(decay +
dt_bias)` clamped at the lower bound, `1 / (1 + exp(-x))`), and runs FLA's recurrence on the token's three
Householder steps with FLA's own expressions (BK = 128, one warp; L2 norm of q and k in
the kernel, decay applied on the first step only, q read on the last step only), storing the state once per token
into the token's slot. With RECORD, a window may have more tokens than SLOTS: those store no state but their gates in
`OverflowStates`, which holds their q | k | v (`mixed_qkv`) as well. With KEEP_UPDATES, only the first token of a
speculative window stores its state (replayed_states.py). Meant to be bit-identical to the FLA path (checked by bench/t_gdpdec.py).
"""

import os

import torch

from vllm.model_executor.layers.mamba.replayed_states import (
    ENABLED as REPLAY,
    VALUE_BLOCK,
    apply_update,
    replay_update,
)
from vllm.triton_utils import tl, tldevice, triton

ENABLED = REPLAY or os.environ.get("VLLM_ML5_GDP_DEC_FUSED", "0").lower() in ("1", "true")


@triton.jit(do_not_specialize=["N"])
def _gdp_dec_kernel(
    qkv, s_qkv, dec, s_dec, bl, s_bl, a_log, dt_bias, lower_bound,
    h0, s_h0, o, s_o, cu, idx, s_idx_n, s_idx_t, nacc, scale, N, gates,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NH: tl.constexpr, BV: tl.constexpr,
    HAS_LB: tl.constexpr, IS_SPEC: tl.constexpr, SLOTS: tl.constexpr, RECORD: tl.constexpr,
    KEEP_UPDATES: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = tl.load(cu + i_n).to(tl.int64)
    eos = tl.load(cu + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return
    if IS_SPEC:
        i_t0 = tl.load(nacc + i_n).to(tl.int64) - 1
    else:
        i_t0 = 0
    slots = idx + i_n * s_idx_n
    if KEEP_UPDATES:
        state_idx = tl.load(slots).to(tl.int64)
    else:
        state_idx = tl.load(slots + i_t0 * s_idx_t).to(tl.int64)
    if state_idx <= 0:
        return
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    p_h = h0 + i_h * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.zeros([BV, K], dtype=tl.float32)
    b_h += tl.load(p_h + state_idx * s_h0).to(tl.float32)
    updates = h0 + (i_h * V + i_v * BV) * K
    if KEEP_UPDATES:
        for t in range(1, i_t0 + 1):
            slot = tl.load(slots + t * s_idx_t).to(tl.int64)
            b_h = replay_update(b_h, updates + slot * s_h0, K, NH, BV)
    neg_a = -tldevice.exp(tl.load(a_log + i_h).to(tl.float32))
    dtb = tl.load(dt_bias + i_h).to(tl.float32)
    for t in range(0, T):
        tok = bos + t
        # log decay, as compute_log_decay
        x = tl.load(dec + tok * s_dec + i_h).to(tl.float32) + dtb
        sp = tl.where(x > 20.0, x, tldevice.log1p(tldevice.exp(x)))
        b_g = neg_a * sp
        if HAS_LB:
            b_g = tl.maximum(b_g, lower_bound)
        row = qkv + tok * s_qkv
        b_q = tl.load(row + i_h * K + o_k).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q = b_q * scale
        b_h *= tl.exp(b_g)
        gate = gates + (tok * H + i_h) * (1 + NH)
        if RECORD and i_v == 0:
            tl.store(gate, b_g)
        slot = tl.zeros([], dtype=tl.int64)
        if t < SLOTS:
            slot = tl.load(slots + t * s_idx_t).to(tl.int64)
        update = updates + slot * s_h0
        keep_update = KEEP_UPDATES and t > 0 and slot > 0
        if keep_update:
            tl.store(update + NH * (K + BV), b_g)
        for j in tl.static_range(NH):
            z = tl.load(bl + tok * s_bl + i_h * NH + j).to(tl.float32)
            b_beta = tl.math.div_rn(1.0, 1.0 + tldevice.exp(-z))
            b_k = tl.load(row + H * K + (i_h * NH + j) * K + o_k).to(tl.float32)
            b_v = tl.load(row + H * K + H * NH * K + (i_h * NH + j) * V + o_v).to(tl.float32)
            b_h = apply_update(b_h, b_k, b_v, b_beta)
            if RECORD and i_v == 0:
                tl.store(gate + 1 + j, b_beta)
            if keep_update:
                tl.store(update + j * K + o_k, b_k)
                tl.store(update + NH * K + j * BV + tl.arange(0, BV), b_v)
                tl.store(update + NH * (K + BV) + 1 + j, b_beta)
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o + tok * s_o + i_h * V + o_v, b_o.to(o.dtype.element_ty))
        if slot > 0 and not keep_update:
            tl.store(p_h + slot * s_h0, b_h.to(h0.dtype.element_ty))


def gdp_decode_fused(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens,
    output: torch.Tensor,
    H: int,
    K: int,
    V: int,
    NH: int,
    gates: torch.Tensor | None = None,
) -> None:
    """mixed_qkv [T, H*K + H*NH*K + H*NH*V] (q | k [H, NH, K] | v [H, NH, V]; unit column stride), decay [T, H],
    beta_logits [T, H, NH], ssm_state [slots, H, V, K], state_indices [N, W], query_start_loc [N + 1],
    num_accepted_tokens [N] or None, output [T, H, V]: updates the slots in place and writes the outputs.
    gates: `OverflowStates.gates`, for windows of more than W tokens, whose mixed_qkv is `OverflowStates.qkv`."""
    N = query_start_loc.shape[0] - 1
    if N <= 0:
        return
    assert mixed_qkv.stride(1) == 1 and decay.stride(1) == 1
    assert beta_logits.stride(2) == 1 and beta_logits.stride(1) == NH
    assert output.stride(2) == 1 and output.stride(1) == V
    assert not REPLAY or ssm_state.dtype == torch.float32
    assert ssm_state.stride(3) == 1 and ssm_state.stride(2) == K and ssm_state.stride(1) == V * K
    BV = VALUE_BLOCK
    _gdp_dec_kernel[(triton.cdiv(V, BV), N * H)](
        mixed_qkv, mixed_qkv.stride(0), decay, decay.stride(0), beta_logits, beta_logits.stride(0),
        a_log, dt_bias, float(lower_bound) if lower_bound is not None else 0.0,
        ssm_state, ssm_state.stride(0), output, output.stride(0), query_start_loc,
        state_indices, state_indices.stride(0), state_indices.stride(1) if state_indices.dim() > 1 else 1,
        num_accepted_tokens if num_accepted_tokens is not None else query_start_loc,
        K ** -0.5, N, gates if gates is not None else output,
        H=H, K=K, V=V, NH=NH, BV=BV, HAS_LB=lower_bound is not None, IS_SPEC=num_accepted_tokens is not None,
        SLOTS=state_indices.shape[1] if state_indices.dim() > 1 else 1,
        RECORD=gates is not None,
        KEEP_UPDATES=REPLAY and num_accepted_tokens is not None,
        num_warps=1, num_stages=3,
    )
