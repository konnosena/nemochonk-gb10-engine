# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Helpers of the GB10 trunk-prefill micro-benchmarks: GPU timing and heavy-tailed synthetic tensors."""

import statistics

import torch


def gpu_ms(fn, reps: int = 12, warm: int = 3) -> float:
    """Median GPU time of `fn` in ms (CUDA events, `warm` calls discarded)."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative Frobenius error of `a` against the reference `b`."""
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp(min=1e-300))


def heavy(shape, seed: int = 0, df: float = 5.0, outliers: int = 8, gain: float = 8.0,
          device: str = "cuda", dtype=torch.bfloat16) -> torch.Tensor:
    """Student-t rows with a few large columns, the shape of normed transformer activations."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(shape, generator=g, device=device)
    chi = torch.zeros(shape, device=device)
    for _ in range(int(df)):
        chi += torch.randn(shape, generator=g, device=device) ** 2
    x = x / (chi / df).sqrt()
    col = torch.randint(0, shape[-1], (outliers,), generator=g, device=device)
    x[..., col] *= gain
    return x.to(dtype)


def weight(n: int, k: int, seed: int = 1, device: str = "cuda") -> torch.Tensor:
    """[n, k] bf16 weight with per-row and per-column gain spread."""
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((n, k), generator=g, device=device) * 0.02
    w *= torch.exp(0.3 * torch.randn((n, 1), generator=g, device=device))
    w *= torch.exp(0.3 * torch.randn((1, k), generator=g, device=device))
    return w.to(torch.bfloat16)
