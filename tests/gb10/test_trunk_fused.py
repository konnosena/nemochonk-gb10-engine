# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""The fused prefill-trunk kernels (csrc_gb10/tpf) against the passes they replace.

Needs a family-120 GPU and the libraries built for it (ARCH=120a csrc_gb10/build.sh tpf wyp wyr wyf).
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.models.mistral.mistral_large5.nvidia import gated_hq, mtp_fast, trunk_fused, trunk_mx8, wide_hq
from vllm.models.mistral.mistral_large5.nvidia.mlp import clamped_relu2_mx8

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="needs a family-120 GPU",
)

HIDDEN = 3072
ROWS = 1157  # enough for the fused passes, not a multiple of any tile


def rand(*shape, seed: int, scale: float = 1.0, dtype=torch.bfloat16) -> torch.Tensor:
    """Normal values with a few large columns."""
    g = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn(shape, generator=g, device="cuda") * scale
    x[..., :: shape[-1] // 3] *= 20
    return x.to(dtype)


def norm_layer(cls: type[torch.nn.Module], seed: int) -> torch.nn.Module:
    with set_current_vllm_config(VllmConfig()):
        layer = cls(HIDDEN, eps=1e-5).to("cuda", torch.bfloat16)
    layer.weight.data = rand(HIDDEN, seed=seed) + 1
    return layer


def twins(n: int, k: int, fp4: bool, seed: int) -> tuple[torch.nn.Module, trunk_fused.TileTwin]:
    """The same weights as a Humming twin and as one for the fused GEMMs."""
    w = rand(n, k, seed=seed, scale=0.05)
    rows = (trunk_mx8.quantize_nvfp4_rows if fp4 else trunk_mx8.quantize_mxfp8_rows)(w, w.device)
    tile_twin = trunk_fused.TileTwin(*(t.clone() for t in rows))
    if fp4:
        return trunk_mx8._Fp4Twin(*rows, torch.bfloat16), tile_twin
    return trunk_mx8._Mx8Twin(*rows, [n], torch.bfloat16), tile_twin


def wide_pass(streams, mode: int, mode2: int | None, deferred: bool, s8_in=False, s8_out=False, store=True, s8_updates=False):
    """One call of the wide op: a write (after a deferred one), one or two reads."""
    u0, u, extra = (rand(ROWS, HIDDEN, seed=s, scale=0.3) for s in (1, 2, 3))
    write, retention, write0, retention0, read, read2 = (
        rand(3, seed=s, dtype=torch.float32) / 10 for s in range(4, 10)
    )
    norm, norm2 = (rand(HIDDEN, seed=s, scale=0.1) + 1 for s in (10, 11))
    second = (None, None, 0.0, False, 0, 0)
    if mode2 is not None:
        second = (read2, norm2, 1e-5, True, mode2, 256)
    if s8_updates:
        u0, u = encode_s8(u0), encode_s8(u)
    pending = (u0, write0, retention0, 0.1) if deferred else (None, None, None, 0.0)
    return wide_hq._wide_hq(
        streams, u, extra, write, retention, 0.1, read, norm, 1e-5, True, mode, 256,
        *second, *pending, store, s8_in, s8_out, s8_update=s8_updates, s8_update0=s8_updates and deferred,
    )  # fmt: skip


def encode_s8(x: torch.Tensor) -> torch.Tensor:
    """BF16 rows -> INT8 values and one BF16 scale per 32, in the first part of as many BF16 rows."""
    rows, width = x.shape
    groups = x.float().view(rows, -1, 32)
    scale = (groups.abs().amax(-1) / 126).bfloat16()
    out = torch.zeros_like(x)
    out.view(torch.int8)[:, :width] = (groups / scale.float()[..., None]).round().view(rows, width)
    out[:, width // 2 : width // 2 + width // 32] = scale
    return out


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
    """Same streams, normed rows and quantized inputs, but for values that the BF16 steps of the Triton kernel round away."""
    streams = rand(ROWS, 3 * HIDDEN, seed=0)
    monkeypatch.setattr(wide_hq, "S8", False)
    want = wide_pass(streams, mode, mode2, deferred, store=store)
    monkeypatch.setattr(wide_hq, "S8", True)
    got = wide_pass(streams, mode, mode2, deferred, store=store)
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        if a.dtype == torch.bfloat16 and a.numel():
            assert (a.float() - b.float()).norm() < 5e-3 * b.float().norm(), f"output {i}"
        elif a.numel():
            a, b = (t.contiguous().view(torch.uint8).flatten() for t in (a, b))
            assert (a != b).float().mean() < 0.1, f"output {i}"


def test_wide_pass_with_int8_updates(monkeypatch):
    monkeypatch.setattr(wide_hq, "S8", True)
    streams = rand(ROWS, 3 * HIDDEN, seed=0)
    a, b = (wide_pass(streams, 3, 2, True, s8_updates=s8) for s8 in (True, False))
    for i in (0, 1, 5):
        assert (a[i].float() - b[i].float()).norm() < 0.01 * b[i].float().norm(), f"output {i}"


def test_premix_replaces_the_streams(monkeypatch):
    """The pass after the mixer gives the same rows from the streams as from what the pass before left for it."""
    monkeypatch.setattr(wide_hq, "S8", True)
    streams, u, u2 = rand(ROWS, 3 * HIDDEN, seed=0), rand(ROWS, HIDDEN, seed=1), rand(ROWS, HIDDEN, seed=2)
    write, keep, write2, keep2, read, read2 = (rand(3, seed=s, dtype=torch.float32) / 10 for s in range(4, 10))
    norm = rand(HIDDEN, seed=10, scale=0.1) + 1
    one = (None, None, 0.0, False, 0, 0, None, None, None, 0.0)
    stored = wide_hq._wide_hq(
        streams, u, None, write, keep, 0.1, read, norm, 1e-5, True, 3, 256, *one, True, False, True,
        next_retention_logit=keep2, next_forget=0.2, next_read_logit=read2,
    )[0]  # fmt: skip
    a, b = (
        wide_hq._wide_hq(
            stored, u2, None, write2, keep2, 0.2, read2, norm, 1e-5, True, 3, 256, *one, False, True, False, premix_in=premix
        )[1].float()
        for premix in (True, False)
    )
    assert (a - b).norm() < 0.01 * b.norm()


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
    assert (err <= step * 1.01).all()  # half a step, and half a unit of the BF16 rows in `exact`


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


def test_gemm_writes_int8_updates():
    _, w = twins(HIDDEN, 1536, False, seed=1)
    q, s = trunk_mx8.quantize_mxfp8_rows(rand(ROWS, 1536, seed=2), torch.device("cuda"))
    want, got = w.run_q(q, s).float(), trunk_fused._gemm(w, q, s, s8=True)
    scale = got[:, HIDDEN // 2 : HIDDEN // 2 + HIDDEN // 32].float()
    got = got.view(torch.int8)[:, :HIDDEN].reshape(ROWS, -1, 32) * scale[..., None]
    step = want.view(ROWS, -1, 32).abs().amax(-1, keepdim=True) / 127
    assert ((got - want.view(ROWS, -1, 32)).abs() <= step * 1.01).all()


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


def test_split_gemm_matches_two_gemms():
    """The latent down-projection in BF16 with the router in FP32 behind it; the router has fewer rows than a tile here."""
    (_, down), (_, gate) = twins(768, HIDDEN, False, seed=1), twins(32, HIDDEN, False, seed=3)
    q, s, _ = quantized(rand(ROWS, HIDDEN, seed=2), False)
    latent, logits = trunk_fused.split_gemm(torch.cat([down.tiles, gate.tiles]), q, s, 768, 32)
    assert torch.equal(latent, down.run_q(q, s))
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


def test_gdp_input_matches_conv_and_norm_of_the_gemm():
    """Projection, causal conv from the sequences' states, SiLU and q / k norms, against the same steps in FP32."""
    lengths, slots, resumed = [1, 2, 130, 56, 968], [4, 0, 2, 5, 1], [1, 0, 1, 0, 1]
    checkpoints = [0, 0, 128, 3, 64]  # rows before it, 0: none
    nqk, nqkv, n = 512, 640, 768
    assert sum(lengths) == ROWS
    _, twin = twins(n, HIDDEN, True, seed=1)
    x = quantized(rand(ROWS, HIDDEN, seed=2), True)
    states, filters = rand(6, nqkv, 3, seed=3, scale=20), rand(nqkv, 4, seed=4, scale=0.5)
    starts = torch.tensor([0, *lengths]).cumsum(0).tolist()
    ints = [torch.tensor(v, dtype=torch.int32, device="cuda") for v in (slots, starts, checkpoints)]
    has = torch.tensor(resumed, dtype=torch.uint8, device="cuda")
    out = torch.empty(ROWS, n, dtype=torch.bfloat16, device="cuda")
    tail, before_checkpoint = (out.new_zeros(len(lengths), 3, nqkv) for _ in range(2))
    rc = trunk_fused._lib().tpf_gemm_gdp(
        *twin.args(ROWS, *x), out.data_ptr(), n, nqk, nqkv, filters.data_ptr(), 4, states.data_ptr(), *states.stride(),
        ints[0].data_ptr(), has.data_ptr(), ints[1].data_ptr(), len(lengths), ints[2].data_ptr(), tail.data_ptr(),
        before_checkpoint.data_ptr(), 1e-6, trunk_fused._stream(out),
    )  # fmt: skip
    assert rc == 0

    raw = twin.run_q(*x)
    assert torch.equal(out[:, nqkv:], raw[:, nqkv:])
    row_bytes = out.view(torch.uint8)
    values = row_bytes[:, :nqk].view(torch.int8).float().view(ROWS, -1, 128)
    qk = (values * row_bytes[:, nqk : nqk + nqk // 32].contiguous().view(torch.float32)[..., None]).flatten(1)
    for i, (a, b) in enumerate(zip(starts, starts[1:])):
        history = states[slots[i]].T if resumed[i] else torch.zeros_like(states[0].T)
        rows = torch.cat([history, raw[a:b, :nqkv]]).float()
        y = torch.nn.functional.silu((rows.unfold(0, 4, 1) * filters.float()).sum(-1))
        want = y[:, :nqk].view(b - a, -1, 128)
        want = (want / (want.square().sum(-1, keepdim=True) + 1e-6).sqrt()).flatten(1)
        assert (qk[a:b] - want).norm() < 0.01 * want.norm(), f"q / k of sequence {i}"
        assert (out[a:b, nqk:nqkv].float() - y[:, nqk:]).norm() < 0.005 * y[:, nqk:].norm(), f"v of sequence {i}"
        kept = min(b - a, 3)
        assert torch.equal(tail[i, 3 - kept :], raw[b - kept : b, :nqkv])
        if c := checkpoints[i]:
            assert torch.equal(before_checkpoint[i], raw[a + c - 3 : a + c, :nqkv])


def test_gdp_prefill_kernels_match_the_delta_rule(monkeypatch):
    """Prep + recurrence, and the one kernel in their place, against the per-step rule in FP64; then the gated norm's MXFP8
    rows, from its own kernel and from the one kernel."""
    lengths, slots, resumed = [1, 2, 130, 56, 968], [4, 0, 2, 5, 1], [1, 0, 1, 0, 1]
    offsets, heads = [0, 0, 128, 0, 64], 2
    nqk, nqkv = heads * 512, heads * 704
    rows = torch.zeros(ROWS, nqkv + heads * 64, dtype=torch.bfloat16, device="cuda")
    unit = torch.nn.functional.normalize(rand(ROWS, 4 * heads, 128, seed=1).float(), dim=-1)
    step = unit.abs().amax(-1, keepdim=True) / 127
    values = (unit / step).round()
    rows.view(torch.int8)[:, :nqk] = values.flatten(1).to(torch.int8)
    rows[:, nqk // 2 : nqk // 2 + 8 * heads].copy_(step[..., 0].contiguous().view(torch.bfloat16))
    rows[:, nqk:nqkv] = rand(ROWS, nqkv - nqk, seed=2)
    rows[:, nqkv:] = out_gate = rand(ROWS, heads * 64, seed=5)
    qk, v = (values * step).double(), rows[:, nqk:nqkv].double().view(ROWS, heads, 3, 64)
    logits = rand(ROWS, 4 * heads, seed=3, scale=0.3)
    decay, beta = logits[:, :heads], logits[:, heads:].reshape(ROWS, heads, 3)
    a_log, dt_bias = torch.linspace(0, 2, heads, device="cuda"), torch.linspace(-3, -1, heads, device="cuda")
    states = rand(6, heads, 64, 128, seed=7, dtype=torch.float32) / 20
    starts = torch.tensor([0, *lengths]).cumsum(0).tolist()
    ints = [torch.tensor(x, dtype=torch.int32, device="cuda") for x in (slots, starts, offsets)]
    metadata = SimpleNamespace(
        num_prefills=len(lengths), prefill_state_indices=ints[0], prefill_query_start_loc=ints[1],
        prefill_has_initial_state=torch.tensor(resumed, dtype=torch.bool, device="cuda"),
        checkpoint=SimpleNamespace(offsets=offsets, checkpoint_offsets=ints[2]),
    )  # fmt: skip

    want, want_state, want_checkpoint = torch.empty(ROWS, heads, 64).double().cuda(), states.double(), {}
    gate = (-a_log.double().exp() * torch.nn.functional.softplus(decay.double() + dt_bias)).clamp(min=-2.0).exp()
    for i, (a, b) in enumerate(zip(starts, starts[1:])):
        s = want_state[slots[i]] * resumed[i]
        for t in range(a, b):
            s = s * gate[t, :, None, None]
            for j in range(3):
                k = qk[t, heads + 3 * torch.arange(heads) + j]
                error = v[t, :, j] - (s @ k[..., None])[..., 0]
                s = s + beta[t, :, j].double().sigmoid()[:, None, None] * error[..., None] * k[:, None]
            want[t] = (s @ qk[t, :heads, :, None])[..., 0] * 128**-0.5
            if t + 1 - a == offsets[i]:
                want_checkpoint[i] = s
        want_state[slots[i]] = s

    norm = SimpleNamespace(
        weight=rand(heads * 64, seed=6), eps=1e-5, group_size=64, norm_before_gate=False, activation="silu")
    monkeypatch.setattr(gated_hq, "GATED_HQ", True)
    errors = []
    for one_kernel in (False, True):
        monkeypatch.setattr(trunk_fused, "GDP_WY", one_kernel)
        pool, exported, out = states.clone(), {}, rows.new_empty(ROWS, heads, 64)
        gdp = SimpleNamespace(
            q_dim=heads * 128, k_dim=heads * 384, v_dim=heads * 192, head_k_dim=128, num_householder=3,
            local_v_heads=heads, A_log=a_log, dt_bias=dt_bias, decay_lower_bound=-2.0, kv_cache=(None, pool),
            _conv_state_and_weight=lambda: (rows.new_zeros(6, nqkv, 3), None), _exports_checkpoints=True,
            _checkpoint_exporter=SimpleNamespace(export=lambda _, **kw: exported.update(kw)),  # noqa: B023
            output_dim=heads * 64, o_norm=norm, o_proj=SimpleNamespace(_ml5_hq=(2, 1)),
        )  # fmt: skip
        tail = rows.new_zeros(len(lengths), 3, nqkv)
        trunk_fused.gdp_prefill(gdp, metadata, trunk_fused.FusedRows(rows, tail, None, None), decay, beta, out)
        got = [out, pool, *(exported["recurrent_checkpoint"][i] for i in want_checkpoint)]
        exact = [want, want_state, *want_checkpoint.values()]
        errors.append([float((x.double() - y).norm() / y.norm()) for x, y in zip(got, exact, strict=True)])
    for old, new in zip(*errors, strict=True):
        assert old < 0.01 and new < 1.1 * old, errors

    x = want * torch.nn.functional.silu(out_gate.double()).view_as(want)
    want = (x / (x.square().mean(-1, keepdim=True) + norm.eps).sqrt()).flatten(1) * norm.weight.double()
    normed = [gated_hq._gated_hq(out.flatten(1), out_gate, norm.weight, norm.eps, 64, 1)[1:]]
    monkeypatch.setattr(trunk_fused, "GDP_NORM", True)
    pool.copy_(states)
    trunk_fused.gdp_prefill(gdp, metadata, trunk_fused.FusedRows(rows, tail, None, None), decay, beta, out)
    normed.append(trunk_fused.take_normed(out))
    old, new = (
        float((q.float().double() * (2.0 ** (s.double() - 127)).repeat_interleave(32, 1) - want).norm() / want.norm()) for q, s in normed
    )
    assert old < 0.035 and new < 1.02 * old, (old, new)  # e4m3 rounding alone is about 0.03


def test_quantized_drafter_and_indexer_inputs():
    """A GEMM on the inputs these kernels quantize against the same GEMM on the bf16 rows of the separate steps. The RMSNorm
    layer rounds to bf16 before its weight too, the kernels do not."""

    def normed(norm: RMSNorm, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return (x * (x.square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt() * norm.weight.float()).bfloat16()

    rows, other, tap = (rand(ROWS, HIDDEN, seed=i) for i in (1, 2, 3))
    taps = torch.stack([tap, other], 1)
    norm_e, norm_h, norm_q = norm_layer(RMSNorm, 1), norm_layer(RMSNorm, 2), norm_layer(LayerNorm, 4)
    norm_q.bias.data = rand(HIDDEN, seed=5)
    shifted = rows + 0.5  # a mean to remove
    query = wide_hq.layer_norm_for(SimpleNamespace(_ml5_hq=(2, 0)), norm_q, shifted)
    for (q, s), want in (
        (mtp_fast.fc3_input_mx8(taps, rows), mtp_fast.fc3_input(taps, rows)),
        (mtp_fast.eagle_input_mx8(rows, norm_e, other, norm_h), torch.cat([normed(norm_e, rows), normed(norm_h, other)], -1)),
        ((query.data, query.scale), norm_q(shifted)),
    ):
        gemm, _ = twins(128, want.shape[1], False, seed=6)
        got, want = gemm.run_q(q, s.view(torch.int32)).float(), gemm.run(want).float()
        assert (got - want).norm() < 2e-3 * want.norm()
    assert torch.equal(wide_hq.layer_norm_for(SimpleNamespace(), norm_q, shifted), norm_q(shifted))
