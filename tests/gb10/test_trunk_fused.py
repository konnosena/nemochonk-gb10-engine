# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""The fused prefill-trunk kernels (csrc_gb10/tpf) against the passes they replace.

Needs a family-120 GPU and the library built for it (SM_ARCHS="121a 120a" csrc_gb10/build.sh tpf).
"""

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia import trunk_fused, trunk_mx8, wide_hq
from vllm.models.mistral.mistral_large5.nvidia.mlp import clamped_relu2_mx8

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="needs a family-120 GPU",
)

HIDDEN = 3072
ROWS = 389  # not a multiple of any tile


def rand(*shape, seed: int, scale: float = 1.0, dtype=torch.bfloat16) -> torch.Tensor:
    """Normal values with a few large columns."""
    g = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn(shape, generator=g, device="cuda") * scale
    x[..., :: shape[-1] // 3] *= 20
    return x.to(dtype)


def twins(n: int, k: int, fp4: bool, seed: int) -> tuple[torch.nn.Module, trunk_fused.TileTwin]:
    """The same weights as a Humming twin and as one for the fused GEMMs."""
    w = rand(n, k, seed=seed, scale=0.05)
    rows = (trunk_mx8.quantize_nvfp4_rows if fp4 else trunk_mx8.quantize_mxfp8_rows)(w, w.device)
    tile_twin = trunk_fused.TileTwin(*(t.clone() for t in rows))
    if fp4:
        return trunk_mx8._Fp4Twin(*rows, torch.bfloat16), tile_twin
    return trunk_mx8._Mx8Twin(*rows, [n], torch.bfloat16), tile_twin


def wide_pass(streams, mode: int, mode2: int | None, deferred: bool, s8_in=False, s8_out=False, store=True):
    """One call of the wide op: a write (after a deferred one), one or two reads."""
    u0, u, extra = (rand(ROWS, HIDDEN, seed=s, scale=0.3) for s in (1, 2, 3))
    write, retention, write0, retention0, read, read2 = (
        rand(3, seed=s, dtype=torch.float32) / 10 for s in range(4, 10)
    )
    norm, norm2 = (rand(HIDDEN, seed=s, scale=0.1) + 1 for s in (10, 11))
    second = (None, None, 0.0, False, 0, 0)
    if mode2 is not None:
        second = (read2, norm2, 1e-5, True, mode2, 256)
    pending = (u0, write0, retention0, 0.1) if deferred else (None, None, None, 0.0)
    return wide_hq._wide_hq(
        streams, u, extra, write, retention, 0.1, read, norm, 1e-5, True, mode, 256,
        *second, *pending, store, s8_in, s8_out,
    )  # fmt: skip


def decode_s8(streams: torch.Tensor) -> torch.Tensor:
    """wide_hq's INT8 stream format -> FP32."""
    rows, width = streams.shape
    q = streams.contiguous().view(torch.int8)[:, :width].reshape(rows, -1, 32)
    scale = streams[:, width // 2 : width // 2 + width // 32]
    return (q.float() * scale.float()[..., None]).view(rows, width)


@pytest.mark.parametrize(
    "mode,mode2,deferred,store",
    [(3, 2, True, True), (3, None, True, True), (2, 0, False, True), (2, 3, False, True), (3, None, False, False)],
)
def test_wide_pass_matches_triton(monkeypatch, mode, mode2, deferred, store):
    """Same streams, normed rows and quantized inputs; an RMS that rounds differently may move a value by one step."""
    streams = rand(ROWS, 3 * HIDDEN, seed=0)
    monkeypatch.setattr(wide_hq, "S8", False)
    want = wide_pass(streams, mode, mode2, deferred, store=store)
    monkeypatch.setattr(wide_hq, "S8", True)
    got = wide_pass(streams, mode, mode2, deferred, store=store)
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        if a.numel() == 0:
            continue
        a, b = (t.contiguous().view(torch.uint8).flatten() for t in (a, b))
        assert (a != b).float().mean() < 1e-4, f"output {i}"


def test_wide_pass_int8_streams(monkeypatch):
    monkeypatch.setattr(wide_hq, "S8", True)
    streams = rand(ROWS, 3 * HIDDEN, seed=0)
    plain = wide_pass(streams, 3, 2, True)
    packed = wide_pass(streams, 3, 2, True, s8_out=True)
    for a, b in zip(packed[1:], plain[1:], strict=True):
        assert torch.equal(a, b)  # the reads use the unrounded streams
    stored, exact = decode_s8(packed[0]), plain[0].float()
    step = exact.view(ROWS, -1, 32).abs().amax(-1, keepdim=True) / 127
    err = (stored - exact).view(ROWS, -1, 32).abs()
    assert (err <= step * 0.51).all()


def test_wide_pass_reads_int8_streams(monkeypatch):
    """INT8 rows with power-of-two scales hold BF16 values exactly, so both formats give the same bits."""
    monkeypatch.setattr(wide_hq, "S8", True)
    g = torch.Generator("cuda").manual_seed(0)
    q = torch.randint(-127, 128, (ROWS, 3 * HIDDEN), generator=g, device="cuda", dtype=torch.int8)
    scale = 2.0 ** torch.randint(-9, 1, (ROWS, 3 * HIDDEN // 32), generator=g, device="cuda")
    packed = torch.zeros(ROWS, 3 * HIDDEN, dtype=torch.bfloat16, device="cuda")
    packed.view(torch.int8)[:, : 3 * HIDDEN] = q
    packed[:, 3 * HIDDEN // 2 :][:, : 3 * HIDDEN // 32] = scale.bfloat16()
    a = wide_pass(packed, 3, 2, True, s8_in=True)
    b = wide_pass(decode_s8(packed).bfloat16(), 3, 2, True)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)


def quantized(x: torch.Tensor, fp4: bool) -> tuple:
    """RMSNorm(x) as an NVFP4 or MXFP8 GEMM input (q, scales, token scales)."""
    zero, norm = torch.zeros(3, device="cuda"), torch.ones(HIDDEN, dtype=x.dtype, device="cuda")
    out = wide_hq._wide_hq(
        x.repeat(1, 3), None, None, None, None, 0.0, zero, norm, 1e-5, False, 3 if fp4 else 2, 256,
        None, None, 0.0, False, 0, 0, None, zero, zero, 0.0, True, False, False,
    )  # fmt: skip
    return out[2], out[3].view(torch.int32), out[4] if fp4 else None


@pytest.mark.parametrize("n,fp4", [(18432, True), (4096, True), (12288, False)])
def test_gemms_are_bit_identical_to_humming(monkeypatch, n, fp4):
    """The plain GEMM and w1 + clamped ReLU^2 -> MXFP8 against the twin and the activation they replace."""
    monkeypatch.setattr(trunk_mx8, "TUNE", True)  # the serving tilings: one accumulator over all of k
    humming, w1 = twins(n, HIDDEN, fp4, seed=1)
    x = quantized(rand(ROWS, HIDDEN, seed=2), fp4)
    y = humming.run_q(*x)
    assert torch.equal(w1.run_q(*x), y)
    want = clamped_relu2_mx8(y, 16.0)
    for a, b in zip(trunk_fused.w1_relu2(w1, *x, 16.0), want, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_two_segment_gemm_is_the_sum_of_two():
    """up_proj and shared w2 side by side = both GEMMs, added before the BF16 rounding."""
    (up, up_tiles), (w2, w2_tiles) = twins(HIDDEN, 768, False, seed=1), twins(HIDDEN, 4096, False, seed=2)
    unpacked = trunk_fused.TileTwin.from_humming(up)
    assert torch.equal(unpacked.tiles, up_tiles.tiles)
    a, b = (trunk_mx8.quantize_mxfp8_rows(rand(ROWS, k, seed=k), torch.device("cuda")) for k in (768, 4096))
    want = up.run_q(a[0], a[1].view(torch.int32)).float() + w2.run_q(b[0], b[1].view(torch.int32)).float()
    got = trunk_fused._gemm(up_tiles, *a, None, w2_tiles, *b)
    # each BF16 result carries up to 2^-9 of its size
    torch.testing.assert_close(got.float(), want, rtol=2**-7, atol=float(want.abs().max()) * 2**-8)


def test_fp32_gemm_rounds_to_the_bf16_one():
    """The router's output format; its weight has fewer rows than a tile here."""
    _, gate = twins(32, HIDDEN, False, seed=1)
    q, s, _ = quantized(rand(ROWS, HIDDEN, seed=2), False)
    logits = trunk_fused._gemm(gate, q, s, dtype=torch.float32)
    assert logits.shape == (ROWS, 32)
    assert torch.equal(logits.bfloat16(), gate.run_q(q, s))


def test_two_term_decay_beta_projection():
    """Two NVFP4 terms of the weight against the BF16 weight, on the same NVFP4 input."""
    w = rand(96, HIDDEN, seed=1, scale=0.05)
    x = quantized(rand(ROWS, HIDDEN, seed=2), True)
    eye = quantized(torch.eye(HIDDEN, dtype=torch.bfloat16, device="cuda"), True)
    a, b = trunk_fused.two_terms(w)
    # the projection of unit rows is the weight itself, up to the rows' common norm
    seen = trunk_fused._gemm(a, *eye, b, *eye[:2]).float().T
    seen *= (w.float() * seen).sum() / seen.square().sum()
    assert (seen - w.float()).norm() < 0.02 * w.float().norm()
    one, two = a.run_q(*x).float(), trunk_fused._gemm(a, *x, b, *x[:2]).float()
    exact = decode_fp4(x) @ w.float().T
    assert (two - exact).norm() < 0.2 * (one - exact).norm()


def decode_fp4(x: tuple) -> torch.Tensor:
    q, s, ts = x
    codes = torch.stack([q & 15, q >> 4], -1).flatten(-2).long()
    lut = torch.tensor(trunk_mx8._E2M1, device=q.device)
    scale = s.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return torch.cat([lut, -lut])[codes] * scale * ts
