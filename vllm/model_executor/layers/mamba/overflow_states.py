# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Windows of more verified rows than a request has state slots.

Every request has a state slot for the token it sampled and for each of the
drafter's tokens. A copied draft is longer. Its first rows use those slots too. Of
the others, the layer keeps the updates of the recurrent state (keys, values and
gates), a fraction of the size of a state, and the inputs of the convolution. After
sampling, `OverflowCommitter` applies the accepted updates to the state in the
request's last slot, so these buffers hold nothing between steps and serve any
request.
"""

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.replayed_states import ENABLED as REPLAY
from vllm.model_executor.layers.mamba.replayed_states import VALUE_BLOCK, apply_update
from vllm.triton_utils import tl, triton
from vllm.v1.spec_decode.copy_drafts import (
    MAX_COPY_BATCH,
    MAX_SHARED_COPIES,
    max_copy_tokens,
)
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext, _memcpy_u64_tiled

_TILES = 16


class OverflowStates:
    """The buffers of one layer."""

    def __init__(
        self,
        num_copies: int,
        num_slots: int,
        conv_shape: tuple[int, int],
        recurrent_shape: tuple[int, int, int],
        num_householder: int,
        dtypes: tuple[torch.dtype, ...],
        device: torch.device,
    ):
        assert not is_conv_state_dim_first(), "The conv state must be [inputs, dim]"
        assert dtypes[1] == torch.float32
        conv_len, conv_dim = conv_shape
        self.num_inputs = conv_len - (num_slots - 1)
        """Inputs before a token that its convolution needs."""
        self.num_copies = num_copies
        self.recurrent_shape = recurrent_shape
        # A window of `conv` for each request, or one longer window. The first is
        # unused, as slot 0 of a cache is.
        num_windows, window_len = self._conv_layout(1)
        num_inputs = num_windows * window_len
        num_windows, window_len = self._conv_layout(1 + num_copies)
        self.conv = torch.empty(
            max(num_inputs, num_windows * window_len),
            conv_dim,
            dtype=dtypes[0],
            device=device,
        )
        num_tokens = max_copy_tokens(num_copies, num_slots - 1)
        # The convolved queries, keys and values.
        self.qkv = torch.empty(num_tokens, conv_dim, dtype=dtypes[0], device=device)
        # Log decay, then the gate of each Householder step.
        self.gates = torch.empty(
            num_tokens,
            recurrent_shape[0],
            1 + num_householder,
            dtype=torch.float32,
            device=device,
        )
        self.conv_rows = torch.arange(
            1, 1 + MAX_COPY_BATCH, dtype=torch.int32, device=device
        )
        self.accepted = torch.ones(MAX_COPY_BATCH, dtype=torch.int32, device=device)

    def _conv_layout(self, max_window: int) -> tuple[int, int]:
        shared = 1 + min(self.num_copies, MAX_SHARED_COPIES)
        if max_window <= shared:
            return 1 + MAX_COPY_BATCH, self.num_inputs + shared - 1
        return 2, self.num_inputs + self.num_copies

    def conv_windows(self, max_window: int) -> torch.Tensor:
        """`conv` as [windows, inputs, dim] for a step with windows of up to
        `max_window` tokens."""
        num_windows, window_len = self._conv_layout(max_window)
        return self.conv[: num_windows * window_len].unflatten(
            0, (num_windows, window_len)
        )

    def load_history(
        self,
        conv_state: torch.Tensor,
        slots: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        max_window: int,
    ) -> torch.Tensor:
        """Start each window with the last inputs that were accepted, and return the
        windows. `conv_state` is [slots, inputs, dim]."""
        windows = self.conv_windows(max_window)
        assert slots.shape[0] < windows.shape[0]
        size = self.num_inputs * conv_state.shape[2]
        _load_history_kernel[(slots.shape[0], triton.cdiv(size, 1024))](
            conv_state,
            conv_state.stride(0),
            conv_state.stride(1),
            slots,
            slots.stride(0),
            num_accepted_tokens,
            windows,
            windows.stride(0),
            SIZE=size,
            BLOCK=1024,
        )
        return windows


@triton.jit
def _load_history_kernel(
    conv_ptr,
    conv_stride_slot: tl.int64,
    conv_stride_input: tl.int64,
    slots_ptr,
    slots_stride: tl.int64,
    num_accepted_ptr,
    window_ptr,
    window_stride: tl.int64,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row * slots_stride).to(tl.int64)
    if slot <= 0:
        return
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(num_accepted_ptr + row) - 1
    source = conv_ptr + slot * conv_stride_slot + first * conv_stride_input
    inputs = tl.load(source + offsets, mask=offsets < SIZE)
    window = window_ptr + (row + 1).to(tl.int64) * window_stride
    tl.store(window + offsets, inputs, mask=offsets < SIZE)


class OverflowCommitter:
    """Brings the slots of the requests to their accepted states, in all layers."""

    def __init__(self, ctx: MambaSpecDecodeGPUContext, layers: list, num_slots: int):
        """`layers` are the Mamba layers in the order of the states of `ctx`."""
        states = [getattr(layer, "overflow_states", None) for layer in layers]
        if None in states:
            raise ValueError("copy_min_match does not support this model's layers.")
        # A convolution and a recurrent state for each layer.
        assert 2 * len(states) == ctx.num_states
        self.ctx = ctx
        self.num_slots = num_slots
        self.states = states[0]
        self.conv, self.qkv, self.gates = (
            torch.tensor(
                [getattr(s, name).data_ptr() for s in states],
                dtype=torch.int64,
                device=ctx.state_base_addrs.device,
            )
            for name in ("conv", "qkv", "gates")
        )

    def commit(
        self,
        windows: torch.Tensor,
        first_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        max_window: int,
    ) -> torch.Tensor:
        """Returns the accepted counts that select the states in the slots.

        For each batch row, `windows` is its row in `OverflowStates.conv_windows` (0
        for a row that verified nothing) and `first_tokens` the row of its first
        token in `OverflowStates.qkv`."""
        ctx, states = self.ctx, self.states
        slots = ctx.aligned_state_indices
        assert slots is not None
        num_reqs, num_layers = windows.shape[0], len(self.conv)
        conv = states.conv_windows(max_window)
        _commit_conv_kernel[(num_reqs, num_layers, _TILES)](
            windows,
            num_sampled,
            slots,
            slots.stride(0),
            slots.stride(1),
            ctx.state_base_addrs,
            ctx.state_block_strides,
            ctx.state_elem_sizes,
            ctx.state_inner_sizes,
            ctx.state_conv_widths,
            ctx.state_group_indices,
            self.conv,
            conv.stride(0) * conv.element_size(),
            NUM_SLOTS=self.num_slots,
            TILES=_TILES,
        )
        num_heads, v_dim, k_dim = states.recurrent_shape
        block = VALUE_BLOCK
        _commit_recurrent_kernel[
            (triton.cdiv(v_dim, block), num_heads * num_layers, num_reqs)
        ](
            windows,
            first_tokens,
            num_sampled,
            slots,
            slots.stride(0),
            slots.stride(1),
            ctx.state_base_addrs,
            ctx.state_block_strides,
            ctx.state_group_indices,
            self.qkv,
            states.qkv.stride(0),
            self.gates,
            H=num_heads,
            K=k_dim,
            V=v_dim,
            NH=states.gates.shape[2] - 1,
            BV=block,
            NUM_SLOTS=self.num_slots,
            KEEP_UPDATES=REPLAY,
            num_warps=1,
        )
        return num_sampled.clamp(max=self.num_slots)


@triton.jit
def _commit_conv_kernel(
    windows_ptr,
    num_sampled_ptr,
    slots_ptr,  # [groups, batch rows, NUM_SLOTS]
    slots_stride_group: tl.int64,
    slots_stride_row: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    conv_addrs_ptr,
    window_bytes: tl.int64,
    NUM_SLOTS: tl.constexpr,
    TILES: tl.constexpr,
):
    row, layer, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    window = tl.load(windows_ptr + row).to(tl.int64)
    if window == 0:
        return
    # Accepted tokens past the slots: the inputs move by them.
    shift = tl.maximum(tl.load(num_sampled_ptr + row) - NUM_SLOTS, 0).to(tl.int64)
    state = 2 * layer
    input_bytes = tl.load(state_inner_sizes_ptr + state) * tl.load(
        state_elem_sizes_ptr + state
    )
    group = tl.load(state_group_indices_ptr + state)
    slot = tl.load(
        slots_ptr + group * slots_stride_group + row * slots_stride_row
    ).to(tl.int64)
    _memcpy_u64_tiled(
        tl.load(conv_addrs_ptr + layer) + window * window_bytes + shift * input_bytes,
        tl.load(state_base_addrs_ptr + state)
        + slot * tl.load(state_block_strides_ptr + state),
        input_bytes * tl.load(state_conv_widths_ptr + state),
        tile,
        COPY_BLOCK_SIZE=1024,
        NUM_TILES=TILES,
    )


@triton.jit
def _commit_recurrent_kernel(
    windows_ptr,
    first_tokens_ptr,
    num_sampled_ptr,
    slots_ptr,  # [groups, batch rows, NUM_SLOTS]
    slots_stride_group: tl.int64,
    slots_stride_row: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_group_indices_ptr,
    qkv_addrs_ptr,
    qkv_stride: tl.int64,
    gates_addrs_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    NH: tl.constexpr,
    BV: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    KEEP_UPDATES: tl.constexpr,
):
    row = tl.program_id(2)
    num_sampled = tl.load(num_sampled_ptr + row)
    if num_sampled <= NUM_SLOTS or tl.load(windows_ptr + row) == 0:
        return
    layer, head = tl.program_id(1) // H, tl.program_id(1) % H
    state = 2 * layer + 1
    group = tl.load(state_group_indices_ptr + state)
    slots = slots_ptr + group * slots_stride_group + row * slots_stride_row
    # The last slot whose state is stored, and the slots with updates after it.
    first_token = 1 if KEEP_UPDATES else NUM_SLOTS
    block_stride = tl.load(state_block_strides_ptr + state) // 4
    o_v = tl.program_id(0) * BV + tl.arange(0, BV)
    base = (
        tl.load(state_base_addrs_ptr + state).to(tl.pointer_type(tl.float32))
        + (head * V + tl.program_id(0) * BV) * K
    )
    h_ptr = (
        base
        + tl.load(slots + first_token - 1).to(tl.int64) * block_stride
        + tl.arange(0, BV)[:, None] * K
        + tl.arange(0, K)[None, :]
    )
    b_h = tl.load(h_ptr)
    first = tl.load(first_tokens_ptr + row).to(tl.int64)
    qkv = tl.load(qkv_addrs_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    gates = tl.load(gates_addrs_ptr + layer).to(tl.pointer_type(tl.float32))
    for token in range(first_token, num_sampled):
        gate = gates + ((first + token) * H + head) * (1 + NH)
        b_h *= tl.exp(tl.load(gate))
        keys = qkv + (first + token) * qkv_stride + (H + head * NH) * K
        values = qkv + (first + token) * qkv_stride + H * (1 + NH) * K + head * NH * V
        for j in tl.static_range(NH):
            b_k = tl.load(keys + j * K + tl.arange(0, K)).to(tl.float32)
            b_v = tl.load(values + j * V + o_v).to(tl.float32)
            b_h = apply_update(b_h, b_k, b_v, tl.load(gate + 1 + j))
    tl.store(h_ptr, b_h)
    if KEEP_UPDATES:
        # The accepted count selects the last slot: make its updates do nothing.
        for i in tl.static_range(1, NUM_SLOTS):
            update = base + tl.load(slots + i).to(tl.int64) * block_stride
            for j in tl.static_range(1 + NH):
                tl.store(update + NH * (K + BV) + j, 0.0)
