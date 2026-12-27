# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Decode-sized routed W2 (sparse_w2_sum) with cold weights: time per call for (teams, ksplit) pairs, with the scales
as bytes and packed (SW2_SCALE4).

    python benchmarks/gb10/bench_sw2_sparse.py 4:8 4:4 2:8

Synthetic layer with the measured statistics of the model: 12.8 % nonzero activations per slot, 20 % for the union
of an expert's slots, and 24 / 65 / 130 valid slots on 17 / 38 / 66 experts for 3 / 8 / 16 rows.
"""

import sys

import torch
from common import gpu_ms, rel

from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as sw2

E, K, N, TOPK, SETS = 512, 4096, 768, 10, 7
LOAD = {3: (24, 17), 8: (65, 38), 16: (130, 66)}


def step(m: int, g: torch.Generator, p: torch.Tensor, order: torch.Tensor):
    slots, experts = LOAD[m]
    pop = torch.exp(0.8 * torch.randn(experts, generator=g, device="cuda"))
    extra = torch.multinomial(pop, slots - experts, replacement=True, generator=g)
    ids = torch.cat((torch.arange(experts, device="cuda"), extra))
    flat = torch.full((m * TOPK,), -1, dtype=torch.int32, device="cuda")
    where = torch.randperm(m * TOPK, generator=g, device="cuda")[:slots]
    flat[where] = order[ids].to(torch.int32)
    h = torch.randn((m * TOPK, K), generator=g, device="cuda").abs()
    h *= torch.rand((m * TOPK, K), generator=g, device="cuda") < p[flat.clamp(min=0).long()]
    w = torch.rand((m, TOPK), generator=g, device="cuda")
    ids = flat.view(m, TOPK)
    sorted_ids, expert_ids, ntp = moe_align_block_size(ids, sw2.ALIGN_BS, E, ignore_invalid_experts=True)
    return h.to(torch.bfloat16), w, ids, sorted_ids, expert_ids, ntp


def main() -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    W = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8, generator=g, device="cuda")
    Sc = torch.randint(112, 120, (E, K // 32, N), dtype=torch.uint8, generator=g, device="cuda")
    p = torch.distributions.Beta(0.25, 1.70).sample((E, K)).cuda()
    configs = [tuple(map(int, a.split(":"))) for a in sys.argv[1:]] or [(4, 4)]
    print(f"{'rows':>4} {'scales':>7} {'read us':>8} " + " ".join(f"{t}:{k:<4}".rjust(9) for t, k in configs) + "  (us per call)")
    for m, (_, experts) in LOAD.items():
        order = torch.randperm(E, generator=g, device="cuda")
        steps = [step(m, g, p, order[(i * experts) % (E - experts):][:experts]) for i in range(max(SETS, 200 // experts))]
        out = torch.zeros((m, N), dtype=torch.bfloat16, device="cuda")
        ref, rows, groups = None, 0, 0
        for h, _, ids, *_ in steps:
            for e in ids[ids >= 0].unique():
                nz = (h[ids.flatten() == e] != 0).any(0)
                rows, groups = rows + int(nz.sum()), groups + int(nz.view(-1, 32).any(1).sum())
        for name, scales in (("bytes", Sc), ("packed", sw2.pack_scales(Sc))):
            line, read = [], (rows * N / 2 + groups * scales.shape[-1]) / len(steps)
            for teams, ks in configs:
                sw2.TEAMS = teams
                i = 0

                def call():
                    nonlocal i
                    h, w, ids, *align = steps[i % len(steps)]
                    i += 1
                    sw2.sparse_w2_sum(h, W, scales, w, ids, out, *align, ksplit=ks)

                line.append(1e3 * gpu_ms(call, reps=8 * len(steps), warm=len(steps)))
                i = 0
                call()
                ref = out.clone() if ref is None else ref
                assert rel(out, ref) < 1e-2, (teams, ks, rel(out, ref))
            print(f"{m:>4} {name:>7} {read / 231e3:>8.1f} " + " ".join(f"{t:>9.1f}" for t in line), flush=True)


if __name__ == "__main__":
    main()
