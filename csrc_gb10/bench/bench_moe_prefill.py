# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Fused routed-expert prefill step, v6 (production flags) against v7 variants, on a synthetic 512-expert layer.

    csrc_gb10/build.sh fpf fpf6 fpf7 fpf7w
    python csrc_gb10/bench/bench_moe_prefill.py                       # the default sweep, under 2 minutes
    python csrc_gb10/bench/bench_moe_prefill.py --tokens 8192 --v7 slots atomic+pf0:4

SW2_SCALE4=1 packs the W2 scales as in production. Needs ~2.5 GB of GPU memory and no checkpoint. Times are GPU times
of the whole step after the slot sort (x quantization + kernel + top-k sum), median of --reps. err is the relative
Frobenius error of the summed output against FP32 activations. A v7 variant is slots | atomic, then any of +x2 (x in two
NVFP4 terms), +keep (activation scratch evict_last in L2), +pfA:B (L2 prefetch A chunks ahead for W13, B for W2) and
+wide (128-slot blocks, needs x2).
"""

import argparse
import os
import pathlib
import sys
import time

os.environ.update(
    SW2_FUSED_V6="1", SW2_FUSED_V6_MIN_M="1200", SW2_FUSED_V6_PF="2", SW2_FUSED_V6_PF_MAX_M="1000000",
    SW2_FUSED_V6_CPA="1", SW2_FUSED_V6_CPA_MIN_M="4096",
)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from moe_synth import H, Layer, reference, relerr  # noqa: E402

from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size  # noqa: E402
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum  # noqa: E402
from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as sw2  # noqa: E402

DEFAULT = ["slots", "atomic", "atomic+keep", "atomic+pf2:2"]
DEFAULT += [s.replace("slots", "slots+x2").replace("atomic", "atomic+x2") for s in DEFAULT]


def parse(spec):
    base, *mods = spec.split("+")
    variant, pf, bm = {"slots": 0, "atomic": 1}[base], (0, 0), 64
    for m in mods:
        if m in ("keep", "x2"):
            variant |= {"keep": 2, "x2": 4}[m]
        elif m == "wide":
            bm = 128
        else:
            pf = tuple(int(v) for v in m.removeprefix("pf").split(":"))
    return variant, pf, bm


def gpu_ms(fn, reps, warm_s=0.4):
    """Median GPU time of fn, after running it for warm_s seconds: an idle GPU needs that long to raise its clocks."""
    t0 = time.time()
    while time.time() - t0 < warm_s:
        fn()
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[reps // 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1200, 4096, 8192, 12288])
    ap.add_argument("--v7", nargs="*", default=DEFAULT, metavar="VARIANT")
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--no-err", action="store_true")
    args = ap.parse_args()

    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, sm_{p.major}{p.minor}, {p.multi_processor_count} SMs, L2 {getattr(p, 'L2_cache_size', 0) >> 20} MB")
    t0 = time.time()
    L = Layer(distinct=64)
    if sw2.SCALE4:
        L.S2 = sw2.pack_scales(L.S2)
    scales = sw2.v7_scale_max(L.S1, L.S2)
    print(f"layer ready in {time.time() - t0:.0f} s; ms per MoE layer (output error)")
    print(f"{'tokens':>7} {'v6':>16} " + " ".join(f"{v:>16}" for v in args.v7))
    for M in args.tokens:
        x, ids, w = L.batch(M)
        topk = ids.size(1)
        ref = None if args.no_err else reference(L, x, ids, w)
        ws = torch.empty((M * (topk + 1), H), dtype=torch.bfloat16, device="cuda")
        slots, work = ws[: M * topk], ws[M * topk :]
        out = torch.empty((M, H), dtype=torch.bfloat16, device="cuda")

        def total():
            moe_fused_mul_sum(inputs=slots.view(M, topk, H), topk_weights=w, topk_ids=ids, outputs=out)

        a6 = moe_align_block_size(ids, sw2.fused_bm(), L.E, None, ignore_invalid_experts=True)
        a7 = {bm: moe_align_block_size(ids, bm, L.E, None, ignore_invalid_experts=True) for bm in (64, 128)}

        def v6():
            sw2.fused_moe_prefill(x, topk, L.W1, L.S1, L.W2, L.S2, slots, *a6, L.clamp)
            total()

        def v7(variant, pf, bm):
            sw2.fused_moe_prefill_v7(
                x, w, L.W1, L.S1, L.W2, L.S2, scales, slots, work, out, *a7[bm], L.clamp, variant=variant, pf=pf,
                bm=bm)
            if not variant & 1:
                total()

        cells = []
        for fn in [v6] + [lambda s=s: v7(*parse(s)) for s in args.v7]:
            ms = gpu_ms(fn, args.reps)
            cells.append(f"{ms:8.3f}" + ("" if ref is None else f" ({relerr(out, ref):.4f})"))
        print(f"{M:>7} " + " ".join(f"{c:>16}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
