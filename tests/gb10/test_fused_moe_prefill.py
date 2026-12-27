# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Fused routed-expert prefill kernels v7 (SW2_FUSED_V7) against FP32 activations and against v6.

Needs the kernel libraries for the local GPU: ``ARCH=120a csrc_gb10/build.sh fpf fpf6 fpf7 fpf7w fpf7wd``
(121a on GB10).
In the production container: ``pytest --noconftest tests/gb10/test_fused_moe_prefill.py`` (tests/conftest.py needs
packages it does not have).
"""

import copy
import pathlib
import sys

import pytest
import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as sw2

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "csrc_gb10" / "bench"))
from moe_synth import H, Layer, reference, relerr  # noqa: E402

LIBS = pathlib.Path(sw2.__file__).parent / "sw2"
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and (LIBS / "_fpf7wd_C.so").exists()),
    reason="needs a GPU and csrc_gb10/build.sh fpf fpf6 fpf7 fpf7w fpf7wd",
)


@pytest.fixture(scope="module")
def layer():
    return Layer(E=24)


def align(L, ids, bm):
    return [t.clone() for t in moe_align_block_size(ids, bm, L.E, None, ignore_invalid_experts=True)]


def run_v7(L, x, ids, w, variant, bm=64, blocks=None):
    M, topk = ids.shape
    ws = torch.empty((M * (topk + 1), H), dtype=torch.bfloat16, device="cuda")
    slots, out = ws[: M * topk], torch.zeros_like(x)  # the sum leaves tokens without an expert untouched
    al = blocks or align(L, ids, bm)
    sw2.fused_moe_prefill_v7(
        x, w, L.W1, L.S1, L.W2, L.S2, sw2.v7_scale_max(L.S1, L.S2), slots,
        ws[M * topk :], out, *al, L.clamp, variant=variant, bm=bm,
    )
    if not variant & 1:
        moe_fused_mul_sum(slots.view(M, topk, H), w, out, topk_ids=ids)
    return out


def run_v6(L, x, ids, w):
    M, topk = ids.shape
    slots, out = x.new_empty((M * topk, H)), torch.empty_like(x)
    al = moe_align_block_size(ids, sw2.fused_bm(), L.E, None, ignore_invalid_experts=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sw2, "FUSED_V6", True)
        mp.setattr(sw2, "FUSED_V6_MIN_M", 0)
        sw2.fused_moe_prefill(x, topk, L.W1, L.S1, L.W2, L.S2, slots, *al, L.clamp)
    moe_fused_mul_sum(slots.view(M, topk, H), w, out, topk_ids=ids)
    return out


# 24 experts, top-10: from a few slots per expert (one partial block) to full and partial blocks
@pytest.mark.parametrize("tokens", [7, 40, 150, 700])
@pytest.mark.parametrize(
    "variant, bm", [(0, 64), (1, 64), (4, 128), (5, 128)], ids=["slots", "atomic", "wide-slots", "wide-atomic"]
)
def test_error_not_above_v6(layer, tokens, variant, bm):
    x, ids, w = layer.batch(tokens)
    ref = reference(layer, x, ids, w)
    err = relerr(run_v7(layer, x, ids, w, variant, bm), ref)
    assert err < 0.12 and err < 1.05 * relerr(run_v6(layer, x, ids, w), ref)


@pytest.mark.parametrize("tokens", [40, 700])
@pytest.mark.parametrize("variant", [4, 5], ids=["slots", "atomic"])
def test_second_x_term_halves_the_error(layer, tokens, variant):
    x, ids, w = layer.batch(tokens)
    ref = reference(layer, x, ids, w)
    one_term = relerr(run_v7(layer, x, ids, w, variant & 1), ref)
    assert relerr(run_v7(layer, x, ids, w, variant), ref) < 0.6 * one_term


def test_slot_variant_is_deterministic_and_atomics_agree(layer):
    x, ids, w = layer.batch(500)
    a = run_v7(layer, x, ids, w, 0)
    assert torch.equal(a, run_v7(layer, x, ids, w, 0))
    # ten BF16 additions per output element instead of one FP32 sum
    assert relerr(run_v7(layer, x, ids, w, 1), a.float()) < 0.01


@pytest.mark.parametrize("variant", [0, 1], ids=["slots", "atomic"])
def test_skipped_slots_do_not_contribute(layer, variant):
    """topk_ids of -1 mark slots without an expert: same output as the same slots at weight zero."""
    x, ids, w = layer.batch(300)
    drop = torch.rand(ids.shape, device="cuda") < 0.3
    drop[:, 0] = False
    got = run_v7(layer, x, ids.masked_fill(drop, -1), w, variant)
    ref = reference(layer, x, ids, w.masked_fill(drop, 0.0))
    assert relerr(got, ref) < 0.12


def test_outlier_tokens(layer):
    """The x scale is per token and per 16 values: a token 2^20 times larger, or zero, leaves the others intact."""
    x, ids, w = layer.batch(200)
    base = run_v7(layer, x, ids, w, 0)
    x2 = x.clone()
    x2[3] *= 2.0**20
    x2[5] = 0
    got = run_v7(layer, x2, ids, w, 0)
    keep = torch.ones(200, dtype=torch.bool, device="cuda")
    keep[[3, 5]] = False
    assert torch.isfinite(got).all()
    # other tokens only see a different set of skipped (all-zero) neurons, which contributes nothing
    assert torch.equal(got[keep], base[keep])
    assert (got[5] == 0).all()


def test_scales_far_below_the_largest(layer):
    """Checkpoint layers have W13 groups 2^60 below the largest scale; v7 counts them as zero."""
    L = copy.copy(layer)
    low = torch.rand(L.S1.shape, device="cuda") < 0.15
    L.S1 = L.S1.masked_fill(low, 62)
    x, ids, w = layer.batch(300)
    assert relerr(run_v7(L, x, ids, w, 0), reference(L, x, ids, w)) < 0.12


def test_low_scale_layer(layer):
    """Weight scales around 2^-67: with inputs larger by the same factor, the output only moves by W2's power of two."""
    x, ids, w = layer.batch(300)
    k1, k2 = (int(s.max()) - 60 for s in (layer.S1, layer.S2))
    L = copy.copy(layer)
    L.S1, L.S2 = layer.S1 - k1, layer.S2 - k2
    got = run_v7(L, x * 2.0**k1, ids, w, 4)
    assert torch.equal(got.float() * 2.0**k2, run_v7(layer, x, ids, w, 4).float())


def run_dense(L, x, ids, w):
    h = torch.randn((ids.numel(), 4096), dtype=x.dtype, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    out = torch.empty((ids.numel(), H), dtype=x.dtype, device="cuda")
    cfg = sw2.dense_cfg(1)
    al = moe_align_block_size(ids, cfg["BM"], L.E, None, ignore_invalid_experts=True)
    sw2.dense_w2(h, L.W2, L.S2, out, *al, cfg)
    return out


@pytest.mark.parametrize("kernel", ["v5", "v6 h mxfp8", "v6 tma", "v6 cp.async", "v7", "v7 wide", "dense"])
def test_packed_w2_scales_do_not_change_the_output(layer, monkeypatch, kernel):
    L = copy.copy(layer)
    L.S2 = sw2.pack_scales(layer.S2)
    assert torch.equal(sw2.unpack_scales(L.S2), layer.S2)
    monkeypatch.setattr(sw2, "FUSED_V6", False)
    monkeypatch.setattr(sw2, "FUSED_V6_VARIANT", 0 if kernel == "v6 h mxfp8" else 1)
    monkeypatch.setattr(sw2, "FUSED_V6_CPA", kernel == "v6 cp.async")
    monkeypatch.setattr(sw2, "FUSED_V6_CPA_MIN_M", 0)
    x, ids, w = layer.batch(700)
    blocks = align(layer, ids, 128)  # the second x term of a slot depends on the slots it shares a block with

    def run(L):
        if kernel == "dense":
            return run_dense(L, x, ids, w)
        if kernel == "v7":
            return run_v7(L, x, ids, w, 0)
        if kernel == "v7 wide":
            return run_v7(L, x, ids, w, 4, 128, blocks)
        if kernel != "v5":
            return run_v6(L, x, ids, w)
        slots = x.new_empty((ids.numel(), H))
        al = moe_align_block_size(ids, sw2.fused_bm(), L.E, None, ignore_invalid_experts=True)
        sw2.fused_moe_prefill(x, ids.shape[1], L.W1, L.S1, L.W2, L.S2, slots, *al, L.clamp)
        return slots

    assert torch.equal(run(L), run(layer))


def test_scale_limit(layer):
    s = layer.S1.clone()
    s[0, 0, 0] = 128
    assert sw2.v7_scale_max(s, layer.S2) is None


@pytest.mark.parametrize(
    "counts",
    [[0], [1], [1500], [1, 15, 16, 17, 31, 113, 127, 128, 129, 145], [2000, 1, 700, 3, 40, 1, 256, 1, 1, 5]],
    ids=["no-slot", "one-slot", "one-expert", "partial-tiles", "uneven"],
)
def test_wide_block_handoff(layer, counts, monkeypatch):
    """counts[i]: slots of expert 2 i, the others get none. The watchdog build turns a stuck wait into an error."""
    packed = copy.copy(layer)
    packed.S2 = sw2.pack_scales(layer.S2)
    x, ids, w = layer.batch(max(*counts, 1))
    for i in range(ids.size(1)):
        ids[:, i] = -1
        ids[: counts[i] if i < len(counts) else 0, i] = 2 * i
    blocks = align(layer, ids, 128)
    with monkeypatch.context() as mp:
        mp.setitem(sw2._V7_LIBS, 128, "_fpf7wd_C.so")
        sw2._libf7.cache_clear()
        got = [run_v7(L, x, ids, w, 4, 128, blocks) for L in (layer, packed, packed)]
        torch.cuda.synchronize()
    sw2._libf7.cache_clear()
    got += [run_v7(L, x, ids, w, 4, 128, blocks) for L in (layer, packed)]
    assert all(torch.equal(g, got[0]) for g in got)
    ref = reference(layer, x, ids, w)
    assert (got[0].float() - ref).norm() <= 0.12 * ref.norm()


def test_off_by_default():
    assert not sw2.FUSED_V7 and not sw2.FUSED_V7_WIDE_MIN_M
