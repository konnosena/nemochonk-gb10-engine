# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Recurrent states of verified rows past a request's own slots.

Every request has a state slot for the token it sampled and for each of the
drafter's tokens. A copied draft is longer. Its first rows use those slots too; the
others write here, and so does the convolution's longer input window. After
sampling, `OverflowCommitter` moves the accepted state to the request's last slot,
so these buffers hold nothing between steps and serve any request.
"""

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.v1.spec_decode.copy_drafts import MAX_COPY_BATCH, MAX_COPY_REQS
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext, _memcpy_u64_tiled

_TILES = 16


class OverflowStates:
    """The buffers of one layer. Row 0 of `conv` is unused, as slot 0 of a cache is."""

    def __init__(
        self,
        num_overflow_rows: int,
        conv_shape: tuple[int, int],
        recurrent_shape: tuple[int, ...],
        dtypes: tuple[torch.dtype, ...],
        device: torch.device,
    ):
        self.recurrent = torch.empty(
            MAX_COPY_REQS * num_overflow_rows,
            *recurrent_shape,
            dtype=dtypes[1],
            device=device,
        )
        assert not is_conv_state_dim_first(), "The conv state must be [inputs, dim]"
        conv_len, conv_dim = conv_shape
        self.conv = torch.empty(
            1 + MAX_COPY_BATCH,
            conv_len + num_overflow_rows,
            conv_dim,
            dtype=dtypes[0],
            device=device,
        )
        self.conv_rows = torch.arange(
            1, 1 + MAX_COPY_BATCH, dtype=torch.int32, device=device
        )
        self.accepted = torch.ones(MAX_COPY_BATCH, dtype=torch.int32, device=device)

    def load_history(
        self,
        conv_state: torch.Tensor,
        slots: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_inputs: int,
    ) -> None:
        """Start each window with the last `num_inputs` inputs that were accepted.
        `conv_state` is [slots, inputs, dim]."""
        slots = slots[:MAX_COPY_BATCH]
        dim = conv_state.shape[2]
        _load_history_kernel[(slots.shape[0], triton.cdiv(num_inputs * dim, 1024))](
            conv_state,
            conv_state.stride(0),
            conv_state.stride(1),
            slots,
            slots.stride(0),
            num_accepted_tokens,
            self.conv,
            self.conv.stride(0),
            SIZE=num_inputs * dim,
            BLOCK=1024,
        )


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
    """Moves the accepted states of all layers to the requests' own slots."""

    def __init__(
        self,
        ctx: MambaSpecDecodeGPUContext,
        layers: list,
        num_slots: int,
        num_overflow_rows: int,
    ):
        """`layers` are the Mamba layers in the order of the states of `ctx`."""
        states = [getattr(layer, "overflow_states", None) for layer in layers]
        if None in states:
            raise ValueError("copy_min_match does not support this model's layers.")
        buffers = [buffer for s in states for buffer in (s.conv, s.recurrent)]
        assert len(buffers) == ctx.num_states
        device = ctx.state_base_addrs.device
        self.ctx = ctx
        self.num_slots = num_slots
        self.num_overflow_rows = num_overflow_rows
        self.addrs = torch.tensor(
            [buffer.data_ptr() for buffer in buffers], dtype=torch.int64, device=device
        )
        self.strides = torch.tensor(
            [buffer.stride(0) * buffer.element_size() for buffer in buffers],
            dtype=torch.int64,
            device=device,
        )

    def commit(
        self,
        conv_rows: torch.Tensor,
        overflow_rows: torch.Tensor,
        num_sampled: torch.Tensor,
    ) -> torch.Tensor:
        """Returns the accepted counts that select the states in the slots.

        For each batch row, `conv_rows` is its row in `OverflowStates.conv` (0 for a
        row that verified nothing) and `overflow_rows` its part from
        `assign_overflow_rows`."""
        ctx = self.ctx
        slots = ctx.aligned_state_indices
        assert slots is not None
        _commit_kernel[(conv_rows.shape[0], ctx.num_states, _TILES)](
            conv_rows,
            overflow_rows,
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
            self.addrs,
            self.strides,
            NUM_SLOTS=self.num_slots,
            NUM_OVERFLOW_ROWS=self.num_overflow_rows,
            TILES=_TILES,
        )
        return num_sampled.clamp(max=self.num_slots)


@triton.jit
def _commit_kernel(
    conv_rows_ptr,
    overflow_rows_ptr,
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
    buffer_addrs_ptr,
    buffer_strides_ptr,
    NUM_SLOTS: tl.constexpr,
    NUM_OVERFLOW_ROWS: tl.constexpr,
    TILES: tl.constexpr,
):
    row, state, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    conv_row = tl.load(conv_rows_ptr + row).to(tl.int64)
    if conv_row == 0:
        return
    # Accepted tokens past the slots: the window moves by them.
    shift = tl.maximum(tl.load(num_sampled_ptr + row) - NUM_SLOTS, 0).to(tl.int64)
    conv_width = tl.load(state_conv_widths_ptr + state)
    size = tl.load(state_inner_sizes_ptr + state) * tl.load(
        state_elem_sizes_ptr + state
    )
    if conv_width > 0:
        column = 0
        source_row = conv_row
        source_offset = shift * size
        size *= conv_width
    else:
        if shift == 0:
            return
        column = NUM_SLOTS - 1
        part = tl.load(overflow_rows_ptr + row).to(tl.int64)
        source_row = part * NUM_OVERFLOW_ROWS + shift - 1
        source_offset = shift * 0
    group = tl.load(state_group_indices_ptr + state)
    slot = tl.load(
        slots_ptr + group * slots_stride_group + row * slots_stride_row + column
    ).to(tl.int64)
    _memcpy_u64_tiled(
        tl.load(buffer_addrs_ptr + state)
        + source_row * tl.load(buffer_strides_ptr + state)
        + source_offset,
        tl.load(state_base_addrs_ptr + state)
        + slot * tl.load(state_block_strides_ptr + state),
        size,
        tile,
        COPY_BLOCK_SIZE=1024,
        NUM_TILES=TILES,
    )
