# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Sparse MQA prefill: the per-query kernel against the one for groups of 6 queries.

    csrc_gb10/build.sh smqa
    NVCC_APPEND_FLAGS=-DSMQA_BOUNDED csrc_gb10/build.sh smqa  # waits that give up after about a second, for new kernels
    python csrc_gb10/bench/bench_smqa.py                      # synthetic selections
    python csrc_gb10/bench/bench_smqa.py --data step.pt ...   # {q, topk, kv, scale} of a real step

Times are GPU times, median of --reps, with the index conversion that only the per-query kernel needs. err is the relative
Frobenius error against FP64 attention over 64 of the queries.
"""

import argparse
import ctypes
import time

import torch

from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa_union as union
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import write_fp8_rows
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import triton_sparse_mqa_fp8_fwd
from vllm.v1.attention.backends.mla.sparse_utils import triton_convert_req_index_to_global_index

PAGE, TOPK = 64, 2048


def selections(tokens: int, context: int, drift: float, seed: int = 0) -> torch.Tensor:
    """Top-k positions for the last `tokens` queries of a context: a score per position that changes slowly from query to
    query, plus noise. More drift, less overlap of neighbours."""
    g = torch.Generator("cuda").manual_seed(seed)
    base = torch.randn(context, generator=g, device="cuda")
    out = torch.full((tokens, TOPK), -1, dtype=torch.int32, device="cuda")
    pos = torch.arange(context, device="cuda")
    for t in range(tokens):
        if t % 8 == 0:
            base = base * (1 - drift**2) ** 0.5 + torch.randn(context, generator=g, device="cuda") * drift
        end = context - tokens + t + 1
        score = base + torch.randn(context, generator=g, device="cuda") * drift
        k = min(TOPK, end)
        out[t, :k] = score.masked_fill(pos >= end, -float("inf")).topk(k).indices.int()
    return out


def synthetic(tokens: int, context: int, drift: float) -> dict:
    g = torch.Generator("cuda").manual_seed(1)
    kv = torch.randn(context, 512, generator=g, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros((1, context, 528), dtype=torch.uint8, device="cuda")
    write_fp8_rows(kv[:, :256], kv[:, 256:], cache, torch.arange(context, device="cuda"))
    q = torch.randn(tokens, 16, 256, generator=g, device="cuda", dtype=torch.bfloat16) * 3
    return {"q": q, "kv": cache[0], "topk": selections(tokens, context, drift), "scale": 1 / 16}


def paged(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows in shuffled pages, and the block table."""
    pages = (kv.shape[0] + PAGE - 1) // PAGE
    table = torch.randperm(pages, generator=torch.Generator().manual_seed(2)).int().cuda()
    rows = torch.zeros((pages * PAGE, 528), dtype=torch.uint8, device="cuda")
    pos = torch.arange(kv.shape[0], device="cuda")
    rows[table[pos // PAGE].long() * PAGE + pos % PAGE] = kv
    return rows, table[None]


def exact(q: torch.Tensor, kv: torch.Tensor, topk: torch.Tensor, scale: float) -> torch.Tensor:
    s = kv[:, 512:].contiguous().view(torch.float32).double().repeat_interleave(128, 1)
    x = kv[:, :512].contiguous().view(torch.float8_e4m3fn).float().double() * s
    out = []
    for qi, ix in zip(q.double(), topk):
        r = x[ix[ix >= 0].long()]
        out.append(torch.softmax(qi @ r[:, :256].T * scale, -1) @ r[:, 256:])
    return torch.stack(out)


def gpu_ms(fn, reps: int, warm_s: float = 0.4) -> float:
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


def run(name: str, d: dict, args) -> None:
    q, kv, topk = d["q"].cuda().contiguous(), d["kv"].cuda(), d["topk"].cuda()
    n = q.shape[0]
    rows, table = paged(kv)
    req = torch.zeros(n, dtype=torch.int32, device="cuda")
    old, new = torch.empty_like(q), torch.empty_like(q)
    scratch = torch.empty(args.scratch_mb << 20, dtype=torch.uint8, device="cuda")

    def per_query():
        ix, cnt = triton_convert_req_index_to_global_index(
            req, table, topk, BLOCK_SIZE=PAGE, BLOCK_STRIDE_ROWS=PAGE, NUM_TOPK_TOKENS=TOPK, return_valid_counts=True)
        triton_sparse_mqa_fp8_fwd(q, rows[:, None], ix[:, None], d["scale"], None, cnt, old, final_block_n=32,
                                  final_num_stages=3)

    def grouped(plan_only=False):
        union.prefill(q, rows, topk, req, table, PAGE, PAGE, d["scale"], new, scratch, plan_only)

    def check():
        lost = (ctypes.c_int * 4)()
        if hasattr(union._lib(), "smqa_gave_up") and (union._lib().smqa_gave_up(lost) or any(lost)):
            raise SystemExit(f"{name}: waits given up, by stage: {list(lost)}")

    grouped()
    torch.cuda.synchronize()
    check()
    t_old = gpu_ms(per_query, args.reps) if not args.skip_old else per_query() or float("nan")
    t_new, t_plan = gpu_ms(grouped, args.reps), gpu_ms(lambda: grouped(True), args.reps)
    grouped()
    check()
    pick = torch.arange(0, n, max(1, n // 64), device="cuda")
    ref = exact(q[pick], kv, topk[pick], d["scale"])
    e_old, e_new = (((x[pick].double() - ref).norm() / ref.norm()).item() for x in (old, new))
    print(f"{name:24} {n:6} queries {kv.shape[0]:7} keys | per query {t_old:7.2f} ms | groups {t_new:6.2f} ms "
          f"(plan {t_plan:.2f}) | err {e_old:.2e} {e_new:.2e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--repeat", type=int, default=1, help="run a --data step that many times over in one call")
    ap.add_argument("--contexts", type=int, nargs="*", default=[8192, 32768, 131072])
    ap.add_argument("--drift", type=float, default=0.5)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--scratch-mb", type=int, default=256)
    ap.add_argument("--skip-old", action="store_true")
    args = ap.parse_args()
    for path in args.data:
        d = torch.load(path, weights_only=True)
        d["q"], d["topk"] = (d[k][-args.tokens :].repeat(args.repeat, *[1] * (d[k].ndim - 1)) for k in ("q", "topk"))
        run(path.split("/")[-1], d, args)
    if not args.data:
        for c in args.contexts:
            run("synthetic", synthetic(min(args.tokens, c), c, args.drift), args)


if __name__ == "__main__":
    main()
