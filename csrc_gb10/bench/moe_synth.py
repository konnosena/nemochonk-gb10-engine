# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Synthetic routed-expert layer for the fused prefill kernels (no checkpoint needed).

Weights are produced in the exact layouts the kernels read (Humming MXFP4 W1, k-major MXFP4 W2, see the header of
csrc_gb10/sw2/fpf6_kernels.cu). The statistics follow what is known of the model:
  * x: per-dimension lognormal scale x Student-t(5) noise + a shared mean direction, per-token lognormal scale;
  * every intermediate neuron has its own activation probability, Beta(0.25, 1.14): ~82 % exact zeros per token and
    ~40 % all-zero columns in a block of 32 tokens, realized through the mean direction of x;
  * expert popularity is lognormal(sigma = skew), top-k drawn without replacement (Gumbel).
"""

import torch

H, I, TOPK = 768, 4096, 10
_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def mxfp4(w):
    """w [..., K] -> (codes uint8 [..., K], E8M0 bytes uint8 [..., K / 32]); E = ceil(log2(amax / 6))."""
    g = w.unflatten(-1, (-1, 32))
    amax = g.abs().amax(-1).clamp_min(1e-30)
    e = torch.ceil(torch.log2(amax / 6.0)).clamp(-99, 100)
    y = g * torch.exp2(-e)[..., None]
    a = y.abs()
    th = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), device=w.device)
    c = torch.bucketize(a, th, right=False).to(torch.uint8)
    c |= (y < 0).to(torch.uint8) << 3
    return c.flatten(-2), (e + 127).to(torch.uint8)


def dequant(codes, scale):
    lut = torch.tensor(_LUT, dtype=torch.float32, device=codes.device)
    s = torch.exp2(scale.float() - 127.0).repeat_interleave(32, dim=-1)
    return lut[codes.long()] * s


def _w1_index(dev):
    s = torch.arange(48, device=dev).view(48, 1, 1, 1, 1)
    b = torch.arange(64, device=dev).view(1, 64, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 32, 1, 1)
    jj = torch.arange(4, device=dev).view(1, 1, 1, 4, 1)
    p = torch.arange(8, device=dev).view(1, 1, 1, 1, 8)
    g, q = lane >> 2, lane & 3
    n = 64 * b + 8 * (2 * jj + ((p >> 1) & 1)) + g
    k = 16 * s + 2 * q + (p >> 2) + 8 * (p & 1)
    n, k = torch.broadcast_tensors(n, k)
    return n, k


def pack_w1(codes, scale):
    """codes [E, 4096, 768], scale [E, 4096, 24] -> Humming int32 [E, 48, 8192], uint8 [E, 24, 4096]."""
    n, k = _w1_index(codes.device)
    flat = (n * H + k).flatten()
    c = codes.flatten(1)[:, flat].view(codes.shape[0], 48, 8192, 8).to(torch.int64)
    sh = torch.arange(8, device=codes.device) * 4
    w = (c << sh).sum(-1)
    w = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)
    pos = torch.arange(I, device=codes.device)
    blk, a, t = pos // 64, (pos % 64) // 8, pos % 8
    return w, scale.transpose(1, 2)[:, :, 64 * blk + 8 * t + a].contiguous()


def unpack_w1(W1e, S1e):
    """one expert -> fp32 [4096, 768]"""
    n, k = _w1_index(W1e.device)
    sh = torch.arange(8, device=W1e.device) * 4
    c = ((W1e.view(-1, 1).to(torch.int64) >> sh) & 0xF).to(torch.uint8)
    codes = torch.empty(I * H, dtype=torch.uint8, device=W1e.device)
    codes[(n * H + k).flatten()] = c.flatten()
    pos = torch.arange(I, device=W1e.device)
    blk, a, t = pos // 64, (pos % 64) // 8, pos % 8
    s = torch.empty_like(S1e)
    s[:, 64 * blk + 8 * t + a] = S1e
    return dequant(codes.view(I, H), s.t())


def pack_w2(codes, scale):
    """codes [E, 768, 4096], scale [E, 768, 128] -> k-major uint8 [E, 4096, 384], [E, 128, 768]."""
    ct = codes.transpose(1, 2)
    return ct[..., : H // 2] | (ct[..., H // 2 :] << 4), scale.transpose(1, 2).contiguous()


def unpack_w2(W2e, S2e):
    """one expert -> fp32 [4096, 768]"""
    codes = torch.cat((W2e & 0xF, W2e >> 4), dim=1)  # [K, N]
    return dequant(codes.t(), S2e.t()).t()


class Layer:
    def __init__(self, E=512, distinct=None, seed=0, device="cuda", clamp=16.0, gu_std=1.6, mean=0.5):
        """distinct: generate that many experts and repeat them (separate memory, faster setup)."""
        gen = torch.Generator(device).manual_seed(seed)
        self.E, self.clamp, self.device = E, clamp, device
        self.dim = torch.exp(0.5 * torch.randn(H, generator=gen, device=device))
        self.dim /= self.dim.square().mean().sqrt()
        self.mu = torch.randn(H, generator=gen, device=device)
        self.mu *= mean * H**0.5 / self.mu.norm()
        self.W1 = torch.empty((E, 48, 8192), dtype=torch.int32, device=device)
        self.S1 = torch.empty((E, 24, I), dtype=torch.uint8, device=device)
        self.W2 = torch.empty((E, I, H // 2), dtype=torch.uint8, device=device)
        self.S2 = torch.empty((E, I // 32, H), dtype=torch.uint8, device=device)
        beta = torch.distributions.Beta(0.25, 1.14)
        torch.manual_seed(seed + 1)
        D = min(distinct or E, E)
        for s in range(0, D, 8):
            n = min(8, D - s)
            w = torch.randn((n, I, H), generator=gen, device=device)
            p = beta.sample((n, I)).to(device).clamp(1e-6, 1 - 1e-4)
            z = torch.special.ndtri(p)  # P(gu > 0) = p with gu = (z + N(0, 1)) * std
            # noise std of w.x for this neuron; remove the random mean and set the wanted one
            std = (w * self.dim).norm(dim=-1)
            m0 = (w * self.mu).sum(-1)
            w += ((z * std - m0) / self.mu.square().sum())[..., None] * self.mu
            amp = torch.exp(0.3 * torch.randn((n, I), generator=gen, device=device)) * gu_std / std
            c, sc = mxfp4(w * amp[..., None])
            self.W1[s : s + n], self.S1[s : s + n] = pack_w1(c, sc)
            w = torch.randn((n, H, I), generator=gen, device=device) * (
                0.02 * torch.exp(0.3 * torch.randn((n, H, 1), generator=gen, device=device)))
            c, sc = mxfp4(w)
            self.W2[s : s + n], self.S2[s : s + n] = pack_w2(c, sc)
        for s in range(D, E, D):
            for t in (self.W1, self.S1, self.W2, self.S2):
                t[s : s + D] = t[: min(D, E - s)]
        self.gen = gen

    def batch(self, M, skew=0.7, topk=TOPK):
        d, g = self.device, self.gen
        t = torch.randn((M, H), generator=g, device=d)
        chi = torch.stack([torch.randn((M, H), generator=g, device=d).square() for _ in range(5)]).sum(0) / 5
        t = t / chi.sqrt() / (5 / 3) ** 0.5
        x = (t * self.dim + self.mu) * torch.exp(0.3 * torch.randn((M, 1), generator=g, device=d))
        pop = skew * torch.randn((self.E,), generator=g, device=d)
        u = torch.rand((M, self.E), generator=g, device=d).clamp(1e-9, 1 - 1e-7)
        ids = (pop - torch.log(-torch.log(u))).topk(topk, dim=1).indices.to(torch.int32)
        w = torch.sigmoid(torch.randn((M, topk), generator=g, device=d))
        w = w / w.sum(1, keepdim=True)
        return x.to(torch.bfloat16), ids, w.float()


@torch.no_grad()
def reference(layer, x, ids, w):
    """fp32 activations with the kernels' own quantized weights: the top-k weighted sum [M, H]."""
    M, topk = ids.shape
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    flat, xf, wf = ids.flatten(), x.float(), w.flatten()
    for e in range(layer.E):
        slots = (flat == e).nonzero().flatten()
        if slots.numel() == 0:
            continue
        tok = slots // topk
        gu = xf[tok] @ unpack_w1(layer.W1[e], layer.S1[e]).t()
        h = torch.relu(layer.clamp * torch.tanh(gu / layer.clamp)).square()
        out.index_add_(0, tok, (h @ unpack_w2(layer.W2[e], layer.S2[e])) * wf[slots, None])
    return out


def relerr(a, ref):
    d = a.float() - ref
    return float(d.norm() / ref.norm())
