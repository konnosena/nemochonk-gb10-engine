# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Windows that store one state and updates give the outputs of windows that store a
state per token, bit for bit, and copied states that differ by the rounding of float32."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.replayed_states import ReplayedStateCopies
from vllm.models.mistral.mistral_large5.nvidia import gdp_dec_fused

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

H, K, V, NH, WINDOW, BLOCK = 4, 128, 64, 3, 3, 512
STATE = H * V * K


def on_gpu(values, dtype: torch.dtype = torch.int32) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, device="cuda")


@pytest.fixture
def run(monkeypatch):
    """Decode the same windows; returns the outputs, the states and their context."""
    # [requests, columns]: column 0 is the running block
    slots = on_gpu([[5, 2, 9, 7], [1, 4, 3, 8]])

    def decode(replay: bool, accepted_counts: list[list[int]]):
        monkeypatch.setattr(gdp_dec_fused, "REPLAY", replay)
        generator = torch.Generator("cuda").manual_seed(0)
        randn = lambda *shape: torch.randn(shape, device="cuda", generator=generator)
        states = randn(10, H, V, K)
        accepted, outputs = [1, 1], []
        for step, next_accepted in enumerate(accepted_counts):
            lens = [WINDOW, WINDOW - step % 2]
            tokens = sum(lens)
            output = torch.zeros(tokens, H, V, device="cuda", dtype=torch.bfloat16)
            gdp_dec_fused.gdp_decode_fused(
                randn(tokens, H * (K + NH * (K + V))).bfloat16(),
                randn(tokens, H),
                randn(tokens, H, NH),
                torch.zeros(H, device="cuda"),
                torch.zeros(H, device="cuda"),
                None,
                states,
                slots[:, :WINDOW],
                on_gpu([0, *lens]).cumsum(0, dtype=torch.int32),
                on_gpu(accepted),
                output,
                H,
                K,
                V,
                NH,
            )
            outputs.append(output)
            accepted = next_accepted
        ctx = SimpleNamespace(
            num_states=2,
            block_size=BLOCK,
            block_table_ptrs=on_gpu([slots.data_ptr()], torch.int64),
            block_table_stride_req=slots.stride(0),
            state_base_addrs=on_gpu([0, states.data_ptr()], torch.int64),
            state_block_strides=on_gpu([0, STATE * 4], torch.int64),
            state_group_indices=on_gpu([0, 0]),
        )
        return outputs, states, slots.tolist(), ctx

    return decode


ACCEPTED = [[1, 3], [3, 2], [2, 1], [3, 2]]


def assert_same_state(got: torch.Tensor, want: torch.Tensor) -> None:
    torch.testing.assert_close(got, want, rtol=0, atol=3e-7)


@pytest.fixture
def copies() -> ReplayedStateCopies:
    shapes = ((0, 0), (H, V, K))
    layer = SimpleNamespace(num_householder=NH, get_state_shape=lambda: shapes)
    return ReplayedStateCopies([layer])


@pytest.mark.parametrize("column", [1, 3])
def test_states_moved_to_the_next_block(run, copies, column):
    outputs, states, slots, _ = run(False, ACCEPTED)
    replayed_outputs, replayed, _, ctx = run(True, ACCEPTED)
    for output, replayed_output in zip(outputs, replayed_outputs):
        assert torch.equal(output, replayed_output)
    updates = on_gpu([n - 1 for n in ACCEPTED[-1]])
    copies(ctx, on_gpu([0, 1]), on_gpu([0, 0]), updates, dst_col=on_gpu([column] * 2))
    for row, accepted in enumerate(ACCEPTED[-1]):
        want = states[slots[row][accepted - 1]]
        assert_same_state(replayed[slots[row][column]], want)


def test_states_at_a_block_boundary(run, copies):
    """The first request ends on the boundary, the second has not reached it."""
    _, states, slots, _ = run(False, ACCEPTED)
    _, replayed, _, ctx = run(True, ACCEPTED)
    before = replayed.clone()
    copies(
        ctx,
        on_gpu([0, 1]),
        on_gpu([0, 0]),
        on_gpu(ACCEPTED[-1]),
        num_computed=on_gpu([BLOCK, BLOCK - 1]),
    )
    assert_same_state(replayed[slots[0][0]], states[slots[0][ACCEPTED[-1][0] - 1]])
    before[slots[0][0]] = replayed[slots[0][0]]
    assert torch.equal(replayed, before)
