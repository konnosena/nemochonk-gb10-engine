# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""One prefill step of a Gated DeltaProduct layer, kernel by kernel: input projection, prep, recurrence, gated norm, output
projection.

Usage: bench_gdp_prefill.py [ROWS ...]
"""

import os
import re
import sys
from types import SimpleNamespace

os.environ.update({f"VLLM_ML5_GDP_{k}": "1" for k in ("WY", "CONV_FUSE", "WY_CPREP", "WY_CUDA_RECUR", "FUSE_IN")})
os.environ["VLLM_ML5_GATED_HQ"] = "1"

import torch  # noqa: E402
from common import heavy, rel, weight  # noqa: E402

from vllm.models.mistral.mistral_large5.nvidia import gdp_wy_prefill as wy  # noqa: E402
from vllm.models.mistral.mistral_large5.nvidia import gated_hq, trunk_fused, trunk_mx8, wide_hq  # noqa: E402

HIDDEN, HEADS = 3072, 24
Q, K, V = HEADS * 128, HEADS * 3 * 128, HEADS * 3 * 64
N = Q + K + V + HEADS * 64
trunk_mx8.TUNE = True


def layer(rows: int) -> tuple[SimpleNamespace, SimpleNamespace, tuple]:
    """A stand-in for MistralGDPAttention, the metadata of one prefill of `rows` tokens, and its decay / beta logits."""
    u = lambda lo, hi: torch.empty(HEADS, device="cuda").uniform_(lo, hi)  # noqa: E731
    conv = torch.randn(Q + K + V, 4, device="cuda").mul_(0.2)
    conv[:, 3] += 1
    states = torch.zeros(4, Q + K + V, 3, dtype=torch.bfloat16, device="cuda")
    ssm = torch.zeros(4, HEADS, 64, 128, device="cuda")
    ints = lambda *v: torch.tensor(v, dtype=torch.int32, device="cuda")  # noqa: E731
    metadata = SimpleNamespace(
        num_prefills=1, num_decode_tokens=0, num_spec_decodes=0, num_prefill_tokens=rows, num_actual_tokens=rows,
        prefill_state_indices=ints(1), prefill_has_initial_state=ints(0).bool(), prefill_query_start_loc=ints(0, rows),
        checkpoint=None)
    gdp = SimpleNamespace(
        q_dim=Q, k_dim=K, v_dim=V, head_k_dim=128, head_v_dim=64, num_householder=3, local_v_heads=HEADS, tp_size=1,
        prefills_in_cudnn=False, _exports_checkpoints=False, _checkpoint_exporter=SimpleNamespace(state_len=3),
        _conv_state_and_weight=lambda: (states, conv.bfloat16()), kv_cache=(states, ssm), _metadata=lambda: metadata,
        output_dim=HEADS * 64, o_proj=SimpleNamespace(_ml5_hq=(2, 1)), o_norm=SimpleNamespace(
            weight=weight(1, HEADS * 64, seed=3)[0] * 50, eps=1e-5, group_size=64, norm_before_gate=False, activation="silu"),
        A_log=u(1, 16).log(), dt_bias=u(1e-3, 0.1).expm1().log(), decay_lower_bound=-5.0)
    logits = torch.randn(rows, 4 * HEADS, device="cuda").bfloat16()
    return gdp, metadata, (logits[:, :HEADS], logits[:, HEADS:].reshape(rows, HEADS, 3))


def kernel_ms(fn, reps: int = 8) -> dict[str, float]:
    """Median GPU time per kernel launch of `fn`."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    times: dict[str, list[float]] = {}
    for e in sorted(prof.events(), key=lambda e: e.time_range.start):
        if e.device_type == torch.autograd.DeviceType.CUDA and "tpf_conv" not in e.name and re.search("kernel|humming", e.name):
            name = re.search(r"\w+(?=<|\(|$)", e.name.replace("(anonymous namespace)::", "").removeprefix("void "))[0]
            times.setdefault(name, []).append(e.device_time / 1e3)
    calls = {(k, i): v[i :: len(v) // reps] for k, v in times.items() for i in range(len(v) // reps)}
    return {f"{k} {i + 1}" if i else k: sorted(v)[reps // 2] for (k, i), v in calls.items()}


def main(rows: int) -> None:
    gdp, metadata, (decay, beta) = layer(rows)
    packed = trunk_mx8.quantize_nvfp4_rows(weight(N, HIDDEN) * 3, torch.device("cuda"))
    tiles = trunk_fused.TileTwin(*(t.clone() for t in packed))
    humming = trunk_mx8._Fp4Twin(*packed, torch.bfloat16)
    zero, norm = torch.zeros(3, device="cuda"), torch.ones(HIDDEN, dtype=torch.bfloat16, device="cuda")
    x = wide_hq._wide_hq(
        heavy((rows, HIDDEN)).repeat(1, 3), None, None, None, None, 0.0, zero, norm, 1e-5, False, 3, 256,
        None, None, 0.0, False, 0, 0, None, zero, zero, 0.0, True, False, False)
    x = (x[2], x[3].view(torch.int32), x[4])
    out = torch.empty(rows, HEADS, 64, dtype=torch.bfloat16, device="cuda")
    o_packed = trunk_mx8.quantize_mxfp8_rows(weight(HIDDEN, HEADS * 64, seed=2), torch.device("cuda"))
    o_tiles = trunk_fused.TileTwin(*(t.clone() for t in o_packed))
    o_humming = trunk_mx8._Mx8Twin(*o_packed, [HIDDEN], torch.bfloat16)

    def project(qkvg, s8: bool):
        _, q, s = gated_hq._gated_hq(out.flatten(1), qkvg[:, Q + K + V :], gdp.o_norm.weight, 1e-5, 64, 1)
        s = s.view(torch.int32)
        return trunk_fused._gemm(o_tiles, q, s, s8=True) if s8 else o_humming.run_q(q, s)
    states, w = gdp._conv_state_and_weight()

    def separate():
        qkv = humming.run_q(*x)
        q, k, v = (qkv[:, :Q].view(rows, HEADS, 128), qkv[:, Q : Q + K].view(rows, HEADS, 3, 128),
                   qkv[:, Q + K : Q + K + V].view(rows, HEADS, 3, 64))
        wy.gdp_wy_prefill(
            q, k, v, decay, beta, gdp.A_log, gdp.dt_bias, gdp.decay_lower_bound, gdp.kv_cache[1],
            metadata.prefill_state_indices, metadata.prefill_has_initial_state, metadata.prefill_query_start_loc, out,
            conv=(w, states))
        return project(qkv, False)

    def fused(one_kernel: bool = False, norm: bool = False):
        trunk_fused.GDP_WY, trunk_fused.GDP_NORM = one_kernel, norm
        qkvg = trunk_fused.gdp_input(gdp, tiles, *x)
        trunk_fused.gdp_prefill(gdp, metadata, gdp._fused_rows, decay, beta, out)
        return project(qkvg, one_kernel)

    results = {}
    paths = {"separate": separate, "fused": fused, "one kernel": lambda: fused(True), "with norm": lambda: fused(True, True)}
    for name, fn in paths.items():
        ms = kernel_ms(fn)
        print(f"{rows} rows, {name}: {sum(ms.values()):.2f} ms = " + ", ".join(f"{k} {v:.2f}" for k, v in ms.items()),
              flush=True)
        states.zero_()
        update = fn()
        if name in ("one kernel", "with norm"):  # INT8 values, then a BF16 scale per 32
            scales = update[:, HIDDEN // 2 :][:, : HIDDEN // 32].float().repeat_interleave(32, 1)
            update = update.view(torch.int8)[:, :HIDDEN] * scales
        results[name] = update.clone(), gdp.kv_cache[1][1].clone()
    for a, b in [("fused", "separate"), ("one kernel", "separate"), ("with norm", "separate"), ("with norm", "one kernel")]:
        print(f"{a} vs {b}: output %.4f, state %.4f" % tuple(rel(x, y) for x, y in zip(results[a], results[b])))


if __name__ == "__main__":
    print(torch.cuda.get_device_name())
    for r in map(int, sys.argv[1:] or [8192]):
        main(r)
        torch.cuda.empty_cache()
