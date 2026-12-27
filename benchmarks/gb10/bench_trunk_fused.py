# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""The fused trunk kernels (csrc_gb10/tpf) next to the passes they replace: time and error.

Usage: bench_trunk_fused.py [ROWS]
"""

import sys

import torch
from common import gpu_ms, heavy, rel, weight

from vllm.models.mistral.mistral_large5.nvidia import trunk_fused, trunk_mx8, wide_hq
from vllm.models.mistral.mistral_large5.nvidia.mlp import clamped_relu2_mx8

ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
H = 3072
trunk_mx8.TUNE = True  # the serving tilings


def twins(n: int, k: int, fp4: bool):
    w = weight(n, k) * 3
    rows = (trunk_mx8.quantize_nvfp4_rows if fp4 else trunk_mx8.quantize_mxfp8_rows)(w, w.device)
    tile_twin = trunk_fused.TileTwin(*(t.clone() for t in rows))
    if fp4:
        return trunk_mx8._Fp4Twin(*rows, torch.bfloat16), tile_twin
    return trunk_mx8._Mx8Twin(*rows, [n], torch.bfloat16), tile_twin


def wide(streams, updates, mode, mode2=None, deferred=True, extra=True, s8_in=False, s8_out=False):
    """A block's wide pass: the deferred write of the block before, the mixer's write, one or two reads."""
    logits = torch.linspace(-0.3, 0.3, 18, device="cuda").view(6, 3)
    norm = torch.ones(H, dtype=torch.bfloat16, device="cuda")
    second = (None, None, 0.0, False, 0, 0) if mode2 is None else (logits[5], norm, 1e-5, True, mode2, 256)
    pending = (updates[0], logits[2], logits[3], 0.1) if deferred else (None, None, None, 0.0)
    return wide_hq._wide_hq(
        streams, updates[1], updates[2] if extra else None, logits[0], logits[1], 0.1, logits[4], norm, 1e-5, True,
        mode, 256, *second, *pending, True, s8_in, s8_out)


def quantized(x, fp4: bool) -> tuple:
    """x as the wide pass hands it to a GEMM: values, scales as int32, row scales (NVFP4 only)."""
    if not fp4:
        q, s = trunk_mx8.quantize_mxfp8_rows(x, x.device)
        return q, s.view(torch.int32), None
    zero, norm = torch.zeros(3, device="cuda"), torch.ones(H, dtype=x.dtype, device="cuda")
    out = wide_hq._wide_hq(
        x.repeat(1, 3), None, None, None, None, 0.0, zero, norm, 1e-5, False, 3, 256,
        None, None, 0.0, False, 0, 0, None, zero, zero, 0.0, True, False, False)
    return out[2], out[3].view(torch.int32), out[4]


def gemms() -> None:
    for name, n, k, fp4 in [
        ("gdp_in", 18432, H, True), ("shared w1", 4096, H, True), ("dense w1", 12288, H, False),
        ("shared w2", H, 4096, False),
    ]:
        humming, tiles = twins(n, k, fp4)
        x = heavy((ROWS, k))
        x = quantized(x, fp4)
        y = humming.run_q(*x)
        line = f"{name:10s} GEMM: old {gpu_ms(lambda: humming.run_q(*x)):.3f}, "
        line += f"tpf {gpu_ms(lambda: tiles.run_q(*x)):.3f} ms, "
        line += f"equal {torch.equal(tiles.run_q(*x), y)}"
        if name.endswith("w1"):
            line += f"; relu2 pass {gpu_ms(lambda: clamped_relu2_mx8(y, 16.0)):.3f}, tpf GEMM + relu2 "
            line += f"{gpu_ms(lambda: trunk_fused.w1_relu2(tiles, *x, 16.0)):.3f} ms"
        print(line, flush=True)
        del humming, tiles, x, y
        torch.cuda.empty_cache()


def moe_outputs() -> None:
    """Latent up-projection + shared w2: two GEMMs (and two residual updates) against one."""
    (up, up_tiles), (w2, w2_tiles) = twins(H, 768, False), twins(H, 4096, False)
    routed, norm = heavy((ROWS, 768)), torch.ones(768, dtype=torch.bfloat16, device="cuda")
    q2, s2, _ = quantized(heavy((ROWS, 4096), seed=1), False)
    q1, s1 = wide_hq.norm_mx8(routed, norm, 1e-5)
    normed = torch.nn.functional.rms_norm(routed.float(), (768,), eps=1e-5).bfloat16()

    def fused():
        return trunk_fused._gemm(up_tiles, *wide_hq.norm_mx8(routed, norm, 1e-5), None, w2_tiles, q2, s2)

    two = up.run(normed).float() + w2.run_q(q2, s2).float()
    print(f"up + w2: two GEMMs {gpu_ms(lambda: (up.run(normed), w2.run_q(q2, s2))):.3f} ms (without the latent norm), one "
          f"{gpu_ms(fused):.3f} ms (with it, {gpu_ms(lambda: wide_hq.norm_mx8(routed, norm, 1e-5)):.3f}); "
          f"rel diff of the sum {rel(fused(), two):.1e}")


def small_heads() -> None:
    """Router and decay / beta projection on the GEMM inputs that exist anyway, against BF16 ones on normed rows."""
    for name, n, fp4 in [("router", 512, False), ("decay/beta", 96, True)]:
        x, w = heavy((ROWS, H)), weight(n, H)
        rms = x.float().square().mean(-1, keepdim=True).sqrt()
        x = (x.float() / rms).bfloat16()
        ref = x.double() @ w.double().T
        q = quantized(x, fp4)
        if fp4:
            a, b = trunk_fused.two_terms(w)
            new = lambda: trunk_fused._gemm(a, *q, b, *q[:2])  # noqa: B023, E731
        else:
            tiles = trunk_fused.TileTwin(*trunk_mx8.quantize_mxfp8_rows(w, w.device))
            new = lambda: trunk_fused._gemm(tiles, *q[:2], dtype=torch.float32)  # noqa: B023, E731
        old = lambda: torch.nn.functional.linear(x, w)  # noqa: B023, E731
        print(f"{name:10s}: BF16 {gpu_ms(old):.3f} ms, error {rel(old(), ref):.4f}; "
              f"on quantized rows {gpu_ms(new):.3f} ms, error {rel(new(), ref):.4f}")


def wide_passes() -> None:
    streams = heavy((ROWS, 3 * H), seed=10)
    updates = [heavy((ROWS, H), seed=i) * 0.3 for i in range(3)]
    for name, kw in {
        "MoE block": dict(mode=3, mode2=2), "dense block": dict(mode=3, extra=False),
        "mixer only": dict(mode=3, mode2=0, deferred=False, extra=False),
    }.items():
        ms = []
        for cuda, s8 in [(False, False), (True, False), (True, True)]:
            wide_hq.S8 = cuda
            st = wide(streams, updates, **kw, s8_out=True)[0] if s8 else streams
            out = wide(st, updates, **kw, s8_in=s8, s8_out=s8)
            ms.append(gpu_ms(lambda: wide(st, updates, **kw, s8_in=s8, s8_out=s8)))
            if not cuda:
                ref = out
            elif not s8:
                err = rel(out[0], ref[0])
        print(f"wide {name:12s}: Triton {ms[0]:.3f}, CUDA {ms[1]:.3f}, CUDA INT8 streams {ms[2]:.3f} ms; "
              f"streams rel diff {err:.1e}")


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), ROWS, "rows")
    gemms()
    moe_outputs()
    small_heads()
    wide_passes()
