# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
# apply_update follows flash-linear-attention (vllm/third_party/flash_linear_attention), MIT License,
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang; see LICENSES/MIT-flash-linear-attention.txt.
"""Recurrent states of a verified window kept as one state and updates.

The state after the window's first token is always accepted, so only it is written to
its slot (VLLM_ML5_GDP_DEC_REPLAY=1). The slots of the later tokens hold their updates
instead: the next step applies the accepted ones to the state it reads. A state that is
copied to another block gets them applied by `copy_replayed_states`.

The updates are stored per value block of a head, at the start of its rows of the state:
keys [NH, K], values [NH, BV], log decay, gates [NH], all float32.
"""

import os

from vllm.triton_utils import tl, triton
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext
from vllm.v1.worker.replayssm_utils import mamba_state_copy_boundary

ENABLED = os.environ.get("VLLM_ML5_GDP_DEC_REPLAY", "0") == "1"
VALUE_BLOCK = 16


@triton.jit
def apply_update(b_h, b_k, b_v, b_beta):
    """A Householder step with key [K] and value [BV] on the state rows [BV, K]."""
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= b_beta
    return b_h + b_v[:, None] * b_k[None, :]


@triton.jit
def replay_update(
    b_h, update, K: tl.constexpr, NH: tl.constexpr, BV: tl.constexpr
):
    gates = update + NH * (K + BV)
    b_h *= tl.exp(tl.load(gates))
    for j in tl.static_range(NH):
        b_k = tl.load(update + j * K + tl.arange(0, K))
        b_v = tl.load(update + NH * K + j * BV + tl.arange(0, BV))
        b_h = apply_update(b_h, b_k, b_v, tl.load(gates + 1 + j))
    return b_h


@triton.jit
def _copy_replayed_states_kernel(
    src_col_ptr,
    dst_col_ptr,
    accepted_ptr,
    num_computed_ptr,
    idx_mapping_ptr,
    block_table_ptrs_ptr,
    block_table_stride: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_group_indices_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    NH: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req = tl.load(idx_mapping_ptr + tl.program_id(1))
    if req < 0:
        return
    src_col = tl.load(src_col_ptr + req)
    if BLOCK_SIZE > 0:
        # After sampling: the state at the last block boundary of the window.
        num_computed = tl.load(num_computed_ptr + req)
        first = num_computed - tl.load(accepted_ptr + req) + 1
        needs_copy, num_updates, dst_col = mamba_state_copy_boundary(
            first, num_computed, BLOCK_SIZE
        )
        needs_copy = needs_copy and (src_col != dst_col or num_updates > 0)
    else:
        # Before a step: the last state, if the window starts in another block.
        num_updates = tl.load(accepted_ptr + req)
        dst_col = tl.load(dst_col_ptr + req)
        needs_copy = src_col >= 0 and src_col != dst_col
    if not needs_copy:
        return
    layer, head = tl.program_id(0) // H, tl.program_id(0) % H
    state = 2 * layer + 1
    group = tl.load(state_group_indices_ptr + state)
    slots = (
        tl.load(block_table_ptrs_ptr + group).to(tl.pointer_type(tl.int32))
        + req * block_table_stride
    )
    block_stride = tl.load(state_block_strides_ptr + state)
    states = tl.load(state_base_addrs_ptr + state).to(tl.pointer_type(tl.float32))
    rows = tl.arange(0, BV)[:, None] * K + tl.arange(0, K)[None, :]
    stride = block_stride // 4
    src = tl.load(slots + src_col).to(tl.int64) * stride
    dst = tl.load(slots + dst_col).to(tl.int64) * stride
    for block in range(V // BV):
        base = states + (head * V + block * BV) * K
        b_h = tl.load(base + src + rows)
        for i in range(1, num_updates + 1):
            slot = tl.load(slots + src_col + i).to(tl.int64)
            b_h = replay_update(b_h, base + slot * stride, K, NH, BV)
        tl.store(base + dst + rows, b_h)


class ReplayedStateCopies:
    """The copies of `MambaSpecDecodeGPUContext` between blocks, for recurrent states."""

    def __init__(self, layers: list):
        """`layers` are the Mamba layers in the order of the states of the context."""
        layer = layers[0]
        self.num_layers = len(layers)
        self.num_householder = layer.num_householder
        self.recurrent_shape = layer.get_state_shape()[1]

    def __call__(
        self,
        ctx: MambaSpecDecodeGPUContext,
        idx_mapping,
        src_col,
        accepted,
        dst_col=None,
        num_computed=None,
    ) -> None:
        """Before a step, to `dst_col` with `accepted` updates; after sampling, given
        the computed tokens, to the last block boundary that they reach."""
        num_heads, v_dim, k_dim = self.recurrent_shape
        assert ctx.num_states == 2 * self.num_layers
        _copy_replayed_states_kernel[
            (num_heads * self.num_layers, idx_mapping.shape[0])
        ](
            src_col,
            dst_col,
            accepted,
            num_computed,
            idx_mapping,
            ctx.block_table_ptrs,
            ctx.block_table_stride_req,
            ctx.state_base_addrs,
            ctx.state_block_strides,
            ctx.state_group_indices,
            H=num_heads,
            K=k_dim,
            V=v_dim,
            NH=self.num_householder,
            BV=VALUE_BLOCK,
            BLOCK_SIZE=0 if num_computed is None else ctx.block_size,
            num_warps=1,
        )
