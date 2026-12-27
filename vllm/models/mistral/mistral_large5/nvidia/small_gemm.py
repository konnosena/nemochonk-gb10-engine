# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""4-bit weights in 17 bytes per 32 values, for the GEMMs of few rows (csrc_gb10/small_gemm.cuh).

A group of 32 has one signed 8-bit scale: its sign lets the end of the code range that reaches further, -8, cover the
group's largest value."""

import torch

GROUP = 32


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[n, 32 k] with |w| <= 0.5 -> codes 0..15, scale bytes, dequantized values. The scale is that of the smallest
    squared error of the group."""
    m = weight.unflatten(1, (-1, GROUP))
    negative = m.amax(-1, keepdim=True) > -m.amin(-1, keepdim=True)
    m = torch.where(negative, -m, m)
    first = ((2 * m.abs().amax(-1, keepdim=True)).clamp(2.0**-14).half().view(torch.int16) >> 7).int()
    best = None
    for d in range(-6, 5):
        byte = (first + d).clamp(8, 127)
        scale = (byte << 7).to(torch.int16).view(torch.half).float() / 16
        code = (m / scale).round().clamp(-8, 7)
        err = (code * scale - m).square().sum(-1, keepdim=True)
        if best is None:
            best, codes, bytes_, values = err, code, byte, code * scale
        else:
            better = err < best
            best = torch.where(better, err, best)
            codes, bytes_ = torch.where(better, code, codes), torch.where(better, byte, bytes_)
            values = torch.where(better, code * scale, values)
    values = torch.where(negative, -values, values)
    scales = (bytes_ | negative * 128).to(torch.uint8)
    return (codes + 8).to(torch.uint8).flatten(1), scales.flatten(1), values.flatten(1)


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """[n, 512 p] codes -> uint8 [p, n, 256]."""
    n, panels = len(codes), codes.shape[1] // 512
    # panel, half, 8 words, 2 blocks, 2 x 8 columns, 4 lanes, 2 columns
    c = codes.view(n, panels, 2, 8, 2, 2, 4, 2).permute(1, 0, 2, 6, 3, 7, 4, 5)
    c = c.reshape(panels, n, 256, 2)  # bytes: words of (column of the pair, block, 8-column half)
    return c[..., 0] | c[..., 1] << 4
