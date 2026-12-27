# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Sparse routed-expert down-projection (W2) for the ML5 / NemoChonk latent MoE.

The routed-expert activation is relu(clamp(x W1))^2, so most entries of the tensor that
feeds W2 are exactly zero (~85% per token, ~80% for the union over the tokens that hit
an expert at batch 16).  0 * w == 0, so the W2 rows of those intermediate neurons are
skipped: exact up to fp32 summation order.

SPARSE_W2=1 (default off):
  * load time: the MXFP4 W2 ([E, N, K/2] codes + [E, N, K/32] E8M0 scales) is re-ordered
    to k-major ([E, K, N/2] + [E, K/32, N]); the Humming copy of W2 is freed, so no second
    copy is kept;
  * decode (M <= SW2_MAX_TOKENS tokens): CUDA kernel (sw2/_sw2_C.so) that reads only the
    W2 rows with a nonzero activation in some slot of the align block, plus a fused
    k-split reduce / top-k weighted sum;
  * prefill and large batches: dense Triton grouped GEMM (tensor cores) on the same layout, or with
    SW2_FUSED_PF=1 one CUDA kernel for the whole routed-expert step (v5, v6 or v7, see the flags below).
"""

import ctypes
import functools
import json
import os
import threading
import time

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, tldevice, triton

logger = init_logger(__name__)

ENABLED = os.environ.get("SPARSE_W2", "0").lower() in ("1", "true")
MAX_TOKENS = int(os.environ.get("SW2_MAX_TOKENS", "512"))
# dev: SW2_A8=1 -> for M > MAX_TOKENS, ReLU^2 is fused with MXFP8 quantization of h
# (e4m3 + E8M0 per 32, same rule as Humming's dynamic-group input quant) and the dense W2 runs as
# W4A8 block-scaled MMA (mma.sync kind::mxf8f6f4, e2m1 codes widened to e4m3 in registers).
A8 = os.environ.get("SW2_A8", "0").lower() in ("1", "true")
A8_CFG_ENV = os.environ.get("SW2_A8_CFG", "")  # "BM,BK,JS,num_warps,num_stages" override (tuning)
A8_SEEN = False
# dev: SW2_FUSE_RELU2=1 -> for M > MAX_TOKENS (BF16 dense path) ReLU^2 is applied inside the
# dense W2 kernel (bit-identical h, one [slots, 4096] BF16 write + read less per MoE layer)
FUSE_RELU2 = os.environ.get("SW2_FUSE_RELU2", "0").lower() in ("1", "true")
# round 4: SW2_Q = 8 / 4 -> prefill W2 with the ReLU^2 output quantized in-kernel to MXFP8
# (e4m3 + E8M0/32, same rule as SW2_A8) or MXFP4 (e2m1 + E8M0/32); 0 = off. Overrides SW2_A8 / SW2_FUSE_RELU2
# for M > SW2_MAX_TOKENS. SW2_Q_CFG = "BM,BK,num_warps,num_stages" override.
QMODE = int(os.environ.get("SW2_Q", "0") or 0)
Q_CFG_ENV = os.environ.get("SW2_Q_CFG", "")
STATS = os.environ.get("SW2_STATS", "0").lower() in ("1", "true")
# SW2_SCALE4=1: keep the W2 scale bytes as 4 bits, [E, K/32, N/2] with the nibbles split as in the codes, when the
# layer's bytes are all 0x70..0x7F (exact). A quarter of what the decode kernel reads is scales.
SCALE4 = os.environ.get("SW2_SCALE4", "0").lower() in ("1", "true")
if SCALE4 and (A8 or QMODE):
    raise ValueError("SW2_SCALE4 does not support SW2_A8 and SW2_Q")
# round 4: SW2_CUDA_PF=1 -> for M > SW2_MAX_TOKENS the W2 step (ReLU^2 fused, BF16) runs as the
# CUDA tensor-core kernel sw2/_sw2p_C.so, which packs per align block only the k with a nonzero activation
# (exact up to fp32 summation order). SW2_CUDA_PF_BM = 16 / 32 align block (default: by M).
CUDA_PF = os.environ.get("SW2_CUDA_PF", "0").lower() in ("1", "true")
CUDA_PF_BM = int(os.environ.get("SW2_CUDA_PF_BM", "0") or 0)
_LIBP = None
# round 4: SW2_FUSED_PF=1 -> for M > SW2_MAX_TOKENS the whole routed-expert step (W13 -> clamped ReLU^2
# -> W2) runs as one CUDA kernel (sw2/_fpf_C.so): MXFP8 activations x MXFP4 weights (mma.sync kind::mxf8f6f4),
# reading Humming's W13 and the k-major W2 in place; the [slots, 4096] intermediate never goes to DRAM.
FUSED_PF = os.environ.get("SW2_FUSED_PF", "0").lower() in ("1", "true")
# SW2_FUSED_X4=1 (experiment): the same kernel built with -DFPF_X4 (sw2/_fpf4_C.so): x as MXFP4 and W1 on the FP4-rate
# MMA (kind::mxf4nvf4, m16n8k64); h stays MXFP8.
FUSED_X4 = os.environ.get("SW2_FUSED_X4", "0").lower() in ("1", "true")
# SW2_FUSED_WS=1: when the fused path will run, size the MoE workspaces for it alone (no [M * topk, 4096] BF16
# buffers; the shared workspace stays ~1.2 GB smaller at 8192 batched tokens).
FUSED_WS = os.environ.get("SW2_FUSED_WS", "0").lower() in ("1", "true")
# round 5: SW2_FUSED_V6=1 -> for M >= SW2_FUSED_V6_MIN_M the fused step runs the v6 kernel
# (sw2/_fpf6_C.so): TMA producer warp + mbarrier ring, h requantized to MXFP4 and W2 on the FP4-rate MMA
# (kind::mxf4nvf4). SW2_FUSED_V6_VARIANT: 0 = h MXFP8 (W2 kind::mxf8f6f4), 1 = h MXFP4 ceil scale, 2 = floor,
# 3 = MSE-min of ceil / ceil - 1. Below the threshold v5 stays faster (kern/fpf_cross.cu: crossover ~M 2200-2800).
FUSED_V6 = os.environ.get("SW2_FUSED_V6", "0").lower() in ("1", "true")
FUSED_V6_VARIANT = int(os.environ.get("SW2_FUSED_V6_VARIANT", "1") or 1)
FUSED_V6_MIN_M = int(os.environ.get("SW2_FUSED_V6_MIN_M", "2560") or 2560)
# SW2_FUSED_V6_PF=n: each expert's first block prefetches its weight chunks n ahead into L2 (0 = off), for
# M <= SW2_FUSED_V6_PF_MAX_M (few blocks per expert: the weight stream is DRAM-latency bound there)
FUSED_V6_PF = int(os.environ.get("SW2_FUSED_V6_PF", "0") or 0)
FUSED_V6_PF_MAX_M = int(os.environ.get("SW2_FUSED_V6_PF_MAX_M", "0") or 0)
# round 9: SW2_FUSED_V6_CPA=1 -> for M >= SW2_FUSED_V6_CPA_MIN_M the v6 kernel loads its weight
# pieces with cp.async producer warps instead of TMA (variant bit 16; GB10 TMA tops out at ~1.07 TB/s L2 -> SMEM,
# cp.async ~2 TB/s; same output bits). Harness: 8192 tokens 10.45 -> 9.83 ms, 12288 tokens 13.70 -> 12.67 ms.
FUSED_V6_CPA = os.environ.get("SW2_FUSED_V6_CPA", "0").lower() in ("1", "true")
FUSED_V6_CPA_MIN_M = int(os.environ.get("SW2_FUSED_V6_CPA_MIN_M", "4096") or 4096)
_LIBF = None
_LIBF6 = None
# SW2_FUSED_V7=1 (needs SW2_FUSED_PF=1) -> for M >= SW2_FUSED_V7_MIN_M the fused step runs the v7 kernel
# (sw2/_fpf7_C.so): x and h as NVFP4, W13 and W2 both on the FP4-rate MMA, W2 rows of neurons that are zero for a
# whole align block (64 slots) never read. Smaller steps, and layers whose scales it cannot represent, use v6 / v5.
# SW2_FUSED_V7_VARIANT (default 5): bit 0: 0 = slots, then the top-k sum (deterministic), 1 = BF16 atomics into the
# output (no slot buffer round trip; the summation order, so the last bit, varies between runs). Bit 1 (+2): ask the
# L2 to keep the activation scratch (evict_last). Bit 2 (+4): x in two NVFP4 terms; without it W13 is faster, but the
# error on real activations is above v6's.
# SW2_FUSED_V7_PF1 / _PF2: L2 prefetch distance in 64-neuron chunks for W13 / W2 (0 = off).
# SW2_FUSED_V7_WIDE_MIN_M=n (0 = off): steps of at least n tokens run v7 with 128-slot blocks (sw2/_fpf7w_C.so), which
# read W13 half as often; the second term of x then only covers the 32 slots with the largest weights of each block.
# Needs bit 2 of the variant; bit 1 and the prefetch distances have no effect there. On GB10 slower at 16384 tokens,
# faster from 20480 on.
FUSED_V7 = os.environ.get("SW2_FUSED_V7", "0").lower() in ("1", "true")
FUSED_V7_VARIANT = int(os.environ.get("SW2_FUSED_V7_VARIANT", "5") or 5)
FUSED_V7_MIN_M = int(os.environ.get("SW2_FUSED_V7_MIN_M", "1200") or 1200)
FUSED_V7_PF1 = int(os.environ.get("SW2_FUSED_V7_PF1", "0") or 0)
FUSED_V7_PF2 = int(os.environ.get("SW2_FUSED_V7_PF2", "0") or 0)
FUSED_V7_WIDE_MIN_M = int(os.environ.get("SW2_FUSED_V7_WIDE_MIN_M", "0") or 0)
_V7_LIBS = {64: "_fpf7_C.so", 128: "_fpf7w_C.so"}  # slots per align block
_v7_scratch: dict[tuple[torch.device, int], torch.Tensor] = {}
KSPLIT_ENV = os.environ.get("SW2_KSPLIT", "")  # e.g. "1:16,2:8,4:8,8:4,16:2,32:2,64:1"
TEAMS = int(os.environ.get("SW2_TEAMS", "4"))
ALIGN_BS = 8
N_OUT = 768

_LIB = None
_stats: torch.Tensor | None = None


def _lib():
    global _LIB
    if _LIB is None:
        path = os.path.join(os.path.dirname(__file__), "sw2", "_sw2_C.so")
        lib = ctypes.CDLL(path)
        vp, i = ctypes.c_void_p, ctypes.c_int
        lib.sw2_sparse_launch.argtypes = [vp, i, vp, vp, vp, i, vp, vp, i, vp, i, i, i, i, i, vp, vp]
        lib.sw2_sparse_launch.restype = i
        lib.sw2_reduce_launch.argtypes = [vp, i, i, vp, vp, i, i, vp, i, vp]
        lib.sw2_reduce_launch.restype = i
        assert lib.sw2_n() == N_OUT and lib.sw2_bm() == ALIGN_BS and lib.sw2_layout() == 3
        _LIB = lib
    return _LIB


def _parse_ksplit(spec: str) -> list[tuple[int, int]]:
    out = []
    for part in spec.split(","):
        m, k = part.split(":")
        out.append((int(m), int(k)))
    return sorted(out)


_KSPLIT = _parse_ksplit(KSPLIT_ENV or "1:16,2:8,4:8,8:4,16:4,32:2,64:2,1000000:1")


def ksplit_for(m: int) -> int:
    for mm, k in _KSPLIT:
        if m <= mm:
            return k
    return 1


# ------------------------------------------------------------------ load-time layout
def is_packed(Sc: torch.Tensor) -> bool:
    return Sc.shape[-1] == N_OUT // 2


def pack_scales(Sc: torch.Tensor) -> torch.Tensor:
    """[..., N] scale bytes within 0x70..0x7F -> [..., N/2]."""
    lo, hi = (Sc & 0xF).chunk(2, dim=-1)
    return lo | (hi << 4)


def unpack_scales(Sc: torch.Tensor) -> torch.Tensor:
    if not is_packed(Sc):
        return Sc
    return torch.cat((Sc & 0xF, Sc >> 4), dim=-1) | 0x70


@torch.no_grad()
def to_kmajor(w2: torch.Tensor, w2_scale: torch.Tensor, chunk: int = 32):
    """[E, N, K/2] codes + [E, N, K/32] scales -> [E, K, N/2] codes + [E, K/32, N] scales
    ([E, K/32, N/2] with SW2_SCALE4)."""
    assert w2.dtype == torch.uint8 and w2_scale.dtype == torch.uint8
    E, N, Kh = w2.shape
    K = Kh * 2
    assert N == N_OUT and K % 512 == 0 and w2_scale.shape == (E, N, K // 32), (
        w2.shape, w2_scale.shape)
    W = torch.empty((E, K, N // 2), dtype=torch.uint8, device=w2.device)
    half = N // 2
    for s in range(0, E, chunk):
        x = w2[s : s + chunk]
        codes = torch.stack((x & 0xF, x >> 4), dim=-1).view(x.shape[0], N, K)  # even k = low
        ct = codes.transpose(1, 2)  # [c, K, N]
        # split packing: byte j = column j (low nibble) | column j + N/2 (high nibble)
        W[s : s + chunk] = ct[..., :half] | (ct[..., half:] << 4)
        del codes, ct
    Sc = w2_scale.transpose(1, 2).contiguous()
    smax = int(Sc.max())
    if smax > 128:
        raise ValueError(f"SPARSE_W2: E8M0 scale byte {smax} > 128 not supported by the kernel")
    if SCALE4:
        if int(Sc.min()) >= 0x70 and smax <= 0x7F:
            Sc = pack_scales(Sc)
        else:
            logger.warning("SW2_SCALE4: scale bytes outside 0x70..0x7F in this layer, not packed")
    # exactness check on a few experts: same dequantized matrix, transposed
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )

    for e in sorted({0, E // 2, E - 1}):
        ref = dequantize_mxfp4_e8m0(w2[e], w2_scale[e], torch.float32)  # [N, K]
        got = dequant_kmajor(W[e], Sc[e])  # [K, N]
        if not torch.equal(ref.t(), got):
            raise RuntimeError(f"SPARSE_W2: k-major re-layout mismatch for expert {e}")
    return W, Sc


_installed = {"layers": 0, "freed": 0, "new": 0}


def install(layer, W: torch.Tensor, Sc: torch.Tensor) -> None:
    """Attach the k-major W2 to the layer and free the Humming W2 (no second copy)."""
    E = W.shape[0]
    freed = 0
    names = []
    for name, p in list(layer.named_parameters(recurse=False)):
        if name.startswith("w2_") and isinstance(p, torch.Tensor):
            freed += p.numel() * p.element_size()
            names.append(f"{name}{tuple(p.shape)}:{p.dtype}")
            p.data = p.data.new_empty((E, 0))
    layer.sw2_weight = W
    layer.sw2_scale = Sc
    if CUDA_PF and not is_packed(Sc):
        layer._sw2_cuda_ok = cuda_pf_ok(Sc)
        if not layer._sw2_cuda_ok:
            logger.warning("SW2_CUDA_PF: scale byte > 128 in this layer, Triton dense W2 kept")
        else:
            _libp()
    if _installed["layers"] == 0:
        if FUSED_PF:
            _libf()
        if FUSED_V6:
            _libf6()
        for bm in {v7_bm(1), v7_bm(1 << 30)} if FUSED_V7 else ():
            _libf7(bm)
        warmup_dense(W, Sc)
        if A8:
            warmup_a8(W, Sc)
        if QMODE:
            warmup_q(W, Sc)
    _installed["layers"] += 1
    # NB no torch.cuda.empty_cache() here: it lets vLLM size the KV cache ~0.5-2 GiB larger than the
    # integrated build, and MemAvailable then fell below 8 GiB during a 128K prefill (2026-12-23 test).
    _installed["freed"] += freed
    _installed["new"] += W.numel() + Sc.numel()
    if _installed["layers"] == 1:
        logger.info("SPARSE_W2: freed Humming %s", ", ".join(names))
    logger.info_once("SPARSE_W2 enabled (k-major routed W2, sparse decode kernel up to %d tokens)",
                     MAX_TOKENS)
    if _installed["layers"] % 7 == 0:
        logger.info("SPARSE_W2: %d layers, Humming W2 freed %.2f GiB, k-major W2 %.2f GiB",
                    _installed["layers"], _installed["freed"] / 2**30, _installed["new"] / 2**30)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequant_kmajor(W: torch.Tensor, Sc: torch.Tensor) -> torch.Tensor:
    """[K, N/2] codes (split packing) + [K/32, N] or packed scales -> fp32 [K, N] (reference / tests)."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=W.device)
    vals = torch.cat((lut[(W & 0xF).int()], lut[(W >> 4).int()]), dim=1)
    sc = unpack_scales(Sc).view(torch.float8_e8m0fnu).float().repeat_interleave(32, dim=0)
    return vals * sc


# ------------------------------------------------------------------ dense path (Triton)
@triton.jit
def _deq_bf16(c, sb):
    # bf16 bits of e2m1(c) * 2^(sb-127), exact: exponent e+sb-1 (e>=1), sb-1 for code 1, 0 for 0
    em = c & 7
    s1 = (sb - 1) << 7
    bits = tl.where(em >= 2, (em << 6) + s1, tl.where(em == 1, s1, 0))
    bits = bits | ((c & 8) << 12)
    return bits.to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit(do_not_specialize=["num_rows"])  # keep ldh/ldo specialized (16-byte vector loads)
def _sw2_dense_kernel(h_ptr, w_ptr, s_ptr, out_ptr, sorted_ids_ptr, expert_ids_ptr, ntp_ptr,
                      num_rows, ldh, ldo, clamp_scale, inv_clamp_scale,
                      K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                      RELU2: tl.constexpr = False, PACKED: tl.constexpr = False):
    """out[slot, :] = h[slot, :] @ W2[e] for the BM slots of one align block (all N columns).

    RELU2 (dev, SW2_FUSE_RELU2): h_ptr is the W13 output and h = bf16(relu(bf16(c*tanh(x/c)))^2)
    is formed in registers with the exact ops of mlp._clamped_relu2_bf16_exact_kernel (bit-identical h),
    which removes one write + one read of the [slots, 4096] BF16 intermediate.
    """
    pid_m = tl.program_id(0)
    if pid_m * BM >= tl.load(ntp_ptr):
        return
    e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if e < 0:
        return
    HALF: tl.constexpr = N // 2
    BN: tl.constexpr = HALF // 3
    rows = tl.load(sorted_ids_ptr + pid_m * BM + tl.arange(0, BM))
    rmask = rows < num_rows
    rows64 = tl.where(rmask, rows, 0).to(tl.int64)
    n0 = tl.arange(0, BN)
    w_base = w_ptr + e * (K * HALF)
    S_ROW: tl.constexpr = HALF if PACKED else N
    s_base = s_ptr + e * ((K // 32) * S_ROW)
    a0 = tl.zeros((BM, BN), dtype=tl.float32)
    a1 = tl.zeros((BM, BN), dtype=tl.float32)
    a2 = tl.zeros((BM, BN), dtype=tl.float32)
    a3 = tl.zeros((BM, BN), dtype=tl.float32)
    a4 = tl.zeros((BM, BN), dtype=tl.float32)
    a5 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(h_ptr + rows64[:, None] * ldh + offs_k[None, :], mask=rmask[:, None],
                    other=0.0)
        if RELU2:
            x = a.to(tl.float32)
            c = (clamp_scale * tldevice.tanh(x * inv_clamp_scale)).to(tl.bfloat16).to(tl.float32)
            r = tl.maximum(0.0, c, tl.PropagateNan.ALL)
            a = (r * r).to(tl.bfloat16)
        offs_g = k0 // 32 + tl.arange(0, BK // 32)
        wrow = w_base + offs_k[:, None] * HALF
        srow = s_base + offs_g[:, None] * S_ROW
        for j in tl.static_range(3):
            wb = tl.load(wrow + j * BN + n0[None, :]).to(tl.int32)
            sl = tl.load(srow + j * BN + n0[None, :]).to(tl.int32)
            if PACKED:
                sh = (sl >> 4) | 0x70
                sl = (sl & 0xF) | 0x70
            else:
                sh = tl.load(srow + HALF + j * BN + n0[None, :]).to(tl.int32)
            sl = tl.reshape(tl.broadcast_to(sl[:, None, :], (BK // 32, 32, BN)), (BK, BN))
            sh = tl.reshape(tl.broadcast_to(sh[:, None, :], (BK // 32, 32, BN)), (BK, BN))
            lo = tl.dot(a, _deq_bf16(wb & 0xF, sl))
            hi = tl.dot(a, _deq_bf16(wb >> 4, sh))
            if j == 0:
                a0 += lo
                a3 += hi
            elif j == 1:
                a1 += lo
                a4 += hi
            else:
                a2 += lo
                a5 += hi
    optr = out_ptr + rows64[:, None] * ldo + n0[None, :]
    m = rmask[:, None]
    ty = out_ptr.dtype.element_ty
    tl.store(optr, a0.to(ty), mask=m)
    tl.store(optr + BN, a1.to(ty), mask=m)
    tl.store(optr + 2 * BN, a2.to(ty), mask=m)
    tl.store(optr + HALF, a3.to(ty), mask=m)
    tl.store(optr + HALF + BN, a4.to(ty), mask=m)
    tl.store(optr + HALF + 2 * BN, a5.to(ty), mask=m)


def _cfg_env(name: str, default: dict) -> dict:
    v = os.environ.get(name, "")
    if not v:
        return default
    bm, bk, nw, ns = (int(x) for x in v.split(","))
    return dict(BM=bm, BK=bk, num_warps=nw, num_stages=ns)


# dev: SW2_DENSE_CFG_SMALL / _BIG = "BM,BK,num_warps,num_stages" override (M <= / > 2048 tokens).
# BK fixed at 32 keeps every output's fp32 accumulation order (BM / warps / stages do not change it).
_DENSE_SMALL = _cfg_env("SW2_DENSE_CFG_SMALL", dict(BM=32, BK=32, num_warps=8, num_stages=3))
_DENSE_BIG = _cfg_env("SW2_DENSE_CFG_BIG", dict(BM=64, BK=32, num_warps=8, num_stages=3))


def dense_cfg(m: int) -> dict:
    """Measured on GB10 (M = tokens, top-10): BM 32 up to ~2K tokens, then BM 64."""
    if m <= 2048:
        return _DENSE_SMALL
    return _DENSE_BIG


_DENSE_CFGS = (dense_cfg(1), dense_cfg(1 << 30))


def warmup_dense(W: torch.Tensor, Sc: torch.Tensor) -> None:
    """JIT-compile every dense config at load time (otherwise the first prefill pays the compile)."""
    dev = W.device
    K = W.shape[1]
    h = torch.zeros((8, K), dtype=torch.bfloat16, device=dev)
    out = torch.empty((8, N_OUT), dtype=torch.bfloat16, device=dev)
    for cfg in _DENSE_CFGS:
        sid = torch.full((cfg["BM"],), 8, dtype=torch.int32, device=dev)
        eid = torch.zeros((1,), dtype=torch.int32, device=dev)
        ntp = torch.full((1,), cfg["BM"], dtype=torch.int32, device=dev)
        dense_w2(h, W, Sc, out, sid, eid, ntp, cfg)
        if FUSE_RELU2:
            dense_w2(h, W, Sc, out, sid, eid, ntp, cfg, relu2_clamp=16.0)
    torch.cuda.synchronize(dev)


def dense_w2(h, W, Sc, out, sorted_ids, expert_ids, ntp, cfg, relu2_clamp=None):
    S, K = h.shape
    c = float(relu2_clamp) if relu2_clamp is not None else 1.0
    _sw2_dense_kernel[(expert_ids.numel(),)](
        h, W, Sc, out, sorted_ids, expert_ids, ntp, S, h.stride(0), out.stride(0), c, 1.0 / c,
        K=K, N=N_OUT, BM=cfg["BM"], BK=cfg["BK"], RELU2=relu2_clamp is not None, PACKED=is_packed(Sc),
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])


# ------------------------------------------------------------------ prefill CUDA path (SW2_CUDA_PF)
def _libp():
    global _LIBP
    if _LIBP is None:
        path = os.path.join(os.path.dirname(__file__), "sw2", "_sw2p_C.so")
        lib = ctypes.CDLL(path)
        vp, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.sw2p_launch.argtypes = [vp, i, vp, vp, vp, vp, vp, vp, i, i, f, i, i, vp]
        lib.sw2p_launch.restype = i
        lib.sw2p_relu2_test.argtypes = [vp, vp, i, f, vp]
        lib.sw2p_relu2_test.restype = i
        _LIBP = lib
    return _LIBP


def _load_fpf(name: str) -> ctypes.CDLL:
    path = os.path.join(os.path.dirname(__file__), "sw2", name)
    lib = ctypes.CDLL(path)
    if not hasattr(lib, "fpf_abi") or lib.fpf_abi() != 2:
        raise RuntimeError(f"{path} does not fit this version: run csrc_gb10/build.sh")
    return lib


def _libf():
    global _LIBF
    if _LIBF is None:
        lib = _load_fpf("_fpf4_C.so" if FUSED_X4 else "_fpf_C.so")
        vp, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.fpf_launch.argtypes = [vp, i, i] + [vp] * 7 + [i, vp, i, i, f, i, vp, vp]
        lib.fpf_launch.restype = i
        lib.fpf_bm.restype = i
        _LIBF = lib
    return _LIBF


def _libf6():
    global _LIBF6
    if _LIBF6 is None:
        lib = _load_fpf("_fpf6_C.so")
        vp, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.fpf6_launch.argtypes = [i, vp, i, i] + [vp] * 7 + [i, i, vp, i, i, f, i, vp]
        lib.fpf6_launch.restype = i
        lib.fpf6_bm.restype = i
        assert lib.fpf6_bm() == _libf().fpf_bm()
        _LIBF6 = lib
    return _LIBF6


@functools.cache
def _libf7(bm: int):
    lib = _load_fpf(_V7_LIBS[bm])
    vp, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    if bm == 64:
        lib.fpf7_xprep.argtypes = [vp, i, i, i, i, vp, vp, vp, vp, i, vp]
    lib.fpf7_launch.argtypes = [i, vp, vp, vp, i] + [vp] * 7 + [i, i, i, vp, vp, i, i, f, i, i, i, vp, i, vp]
    lib.fpf7_scratch_bytes.argtypes = [i]
    lib.fpf7_scratch_bytes.restype = ctypes.c_longlong
    assert lib.fpf7_bm() == bm
    return lib


def v7_bm(M: int) -> int:
    """Align block size of the v7 kernel for a step of M tokens."""
    return 128 if 0 < FUSED_V7_WIDE_MIN_M <= M and FUSED_V7_VARIANT & 4 else 64


def v7_scale_max(S1: torch.Tensor, S2: torch.Tensor) -> tuple[int, int] | None:
    """Largest E8M0 byte of W13 and of W2 (load time: reads the GPU), None when v7 cannot run the layer."""
    m1, m2 = (int(s.view(torch.uint8).max()) for s in (S1, unpack_scales(S2)))
    if not (16 <= m1 <= 127 and 16 <= m2 <= 127):
        logger.warning("SW2_FUSED_V7: scale bytes up to %d / %d in this layer, not used", m1, m2)
        return None
    return m1, m2


def fused_moe_prefill_v7(
    x, topk_weights, W1, S1, W2, S2, scale_max, slots, work, out, sorted_ids, expert_ids, ntp, relu2_clamp,
    variant=FUSED_V7_VARIANT, pf=(FUSED_V7_PF1, FUSED_V7_PF2), bm=64,
) -> None:
    """variant bit 0 = 0: slots[slot, :] = W2[e] relu2(W1[e] x[slot // topk]); 1: out[token, :] = the weighted sum
    of its slots. work: BF16 scratch of at least [M, 434]; scale_max: v7_scale_max of the layer; bm: the size of the
    align blocks (v7_bm)."""
    M, topk = topk_weights.shape
    lib, stream = _libf7(bm), torch.cuda.current_stream(x.device).cuda_stream
    nsm = torch.cuda.get_device_properties(x.device).multi_processor_count
    if (x.device, bm) not in _v7_scratch:
        _v7_scratch[x.device, bm] = torch.zeros(lib.fpf7_scratch_bytes(nsm), dtype=torch.uint8, device=x.device)
    xq = work.data_ptr()
    terms = 2 if variant & 4 else 1
    xs, rs = xq + 384 * M * terms, xq + 432 * M * terms
    dst = out if variant & 1 else slots
    rc = _libf7(64).fpf7_xprep(x.data_ptr(), x.stride(0), M, terms, terms == 1 or bm == 128, xq, xs, rs,
                               out.data_ptr() if variant & 1 else None, out.stride(0), stream)
    rc = rc or lib.fpf7_launch(
        variant, xq, xs, rs, topk, sorted_ids.data_ptr(), expert_ids.data_ptr(), ntp.data_ptr(), W1.data_ptr(),
        S1.data_ptr(), W2.data_ptr(), S2.data_ptr(), is_packed(S2), *scale_max, topk_weights.data_ptr(),
        dst.data_ptr(), dst.stride(0), M * topk, float(relu2_clamp), expert_ids.numel(), *pf,
        _v7_scratch[x.device, bm].data_ptr(), nsm, stream)
    if rc != 0:
        raise RuntimeError(f"fpf7 failed: {rc}")


def fused_bm() -> int:
    return _libf().fpf_bm()


def fused_moe_prefill(x, topk, W1, S1, W2, S2, out, sorted_ids, expert_ids, ntp, relu2_clamp, gu_dbg=None):
    """out[slot, :] = W2[e] relu2(W1[e] x[slot // topk]) for every slot of the align blocks (MXFP8 activations)."""
    assert x.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    assert W1.dtype == torch.int32 and W1.shape[1:] == (48, 8192), tuple(W1.shape)
    S = out.shape[0]
    if FUSED_V6 and gu_dbg is None and x.size(0) >= FUSED_V6_MIN_M:
        pf = FUSED_V6_PF if x.size(0) <= FUSED_V6_PF_MAX_M else 0
        rc = _libf6().fpf6_launch(
            FUSED_V6_VARIANT | (pf << 8) | ((1 << 16) if FUSED_V6_CPA and x.size(0) >= FUSED_V6_CPA_MIN_M else 0), x.data_ptr(), x.stride(0), topk, sorted_ids.data_ptr(), expert_ids.data_ptr(),
            ntp.data_ptr(), W1.data_ptr(), S1.data_ptr(), W2.data_ptr(), S2.data_ptr(), is_packed(S2), W2.shape[0], out.data_ptr(),
            out.stride(0), S, float(relu2_clamp), expert_ids.numel(), torch.cuda.current_stream(x.device).cuda_stream)
        if rc != 0:
            raise RuntimeError(f"fpf6_launch failed: {rc}")
        return
    rc = _libf().fpf_launch(
        x.data_ptr(), x.stride(0), topk, sorted_ids.data_ptr(), expert_ids.data_ptr(), ntp.data_ptr(),
        W1.data_ptr(), S1.data_ptr(), W2.data_ptr(), S2.data_ptr(), is_packed(S2), out.data_ptr(), out.stride(0), S,
        float(relu2_clamp), expert_ids.numel(), 0 if gu_dbg is None else gu_dbg.data_ptr(),
        torch.cuda.current_stream(x.device).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"fpf_launch failed: {rc}")


def cuda_pf_bm(m: int) -> int:
    if CUDA_PF_BM:
        return CUDA_PF_BM
    return 32


def cuda_pf_ok(Sc: torch.Tensor) -> bool:
    """The in-kernel dequant multiplies by bf16 2^(s-1): needs every scale byte <= 128."""
    return int(Sc.max().item()) <= 128


def cuda_dense_w2(h, W, Sc, out, sorted_ids, expert_ids, ntp, bm, relu2_clamp):
    S = h.shape[0]
    assert h.dtype == torch.bfloat16 and out.dtype == torch.bfloat16 and h.shape[1] == W.shape[1]
    rc = _libp().sw2p_launch(
        h.data_ptr(), h.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(), ntp.data_ptr(),
        W.data_ptr(), Sc.data_ptr(), out.data_ptr(), out.stride(0), S, float(relu2_clamp), bm,
        expert_ids.numel(), torch.cuda.current_stream(h.device).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"sw2p_launch failed: {rc}")


# ------------------------------------------------------------------ prefill W4A8 path (SW2_A8, Triton)
# Triton 3.8 lowers tl.dot_scaled(e4m3, e4m3) on sm_121a to
#   mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0
# but decomposes e4m3 x e2m1 to a BF16 mma (CPU compile probe, bench/tt_compile.py, 2026-12-24), so the
# e2m1 weight codes are widened to their exact e4m3 bytes in registers and both operands go in as e4m3.
@triton.jit
def _relu2_mxfp8_kernel(x_ptr, q_ptr, s_ptr, num_rows, ldx, clamp_scale, inv_clamp_scale,
                        K: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    """q[r, k], s[r, k/32] = MXFP8(relu(bf16(c * tanh(x / c)))^2).

    Same numerics as Humming's fused CLAMPED_RELU2_NO_MUL + dynamic-group e4m3 / E8M0 input quant:
    the clamp is rounded to bf16, the square stays fp32, E8M0 = ceil(log2(max(amax / 448, 1e-30)))
    per 32 columns (encode_scale<Float8E8M0>), q = cvt.rn.satfinite.e4m3(h * 2^-E).
    """
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BR + tl.arange(0, BR)
    cols = pid_c * BC + tl.arange(0, BC)
    rmask = rows < num_rows
    r64 = rows.to(tl.int64)
    x = tl.load(x_ptr + r64[:, None] * ldx + cols[None, :], mask=rmask[:, None], other=0.0)
    x = x.to(tl.float32)
    c = (clamp_scale * tldevice.tanh(x * inv_clamp_scale)).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(c, 0.0)
    h = tl.reshape(r * r, (BR, BC // 32, 32))
    amax = tl.max(h, axis=2)
    raw = tl.maximum(tl.math.div_rn(amax, 448.0), 1e-30)
    bits = (raw.to(tl.int32, bitcast=True) + 0x7FFFFF) & 0x7F800000
    inv = (0x7F000000 - bits).to(tl.float32, bitcast=True)  # exactly 2^-E
    q = tl.reshape(h * inv[:, :, None], (BR, BC)).to(tl.float8e4nv)
    tl.store(q_ptr + r64[:, None] * K + cols[None, :], q.to(tl.uint8, bitcast=True),
             mask=rmask[:, None])
    g = pid_c * (BC // 32) + tl.arange(0, BC // 32)
    tl.store(s_ptr + r64[:, None] * (K // 32) + g[None, :], (bits >> 23).to(tl.uint8),
             mask=rmask[:, None])


@triton.jit
def _e2m1_to_e4m3(c):
    """Exact e2m1 code (int32, low 4 bits) -> float8e4nv; |v| in {0, .5, 1, 1.5, 2, 3, 4, 6}."""
    em = c & 7
    bits = tl.where(em >= 2, (em << 2) + 0x30, tl.where(em == 1, 0x30, 0)) | ((c & 8) << 4)
    return bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit(do_not_specialize=["num_rows"])
def _sw2_dense_a8_kernel(q_ptr, qs_ptr, w_ptr, s_ptr, out_ptr, sorted_ids_ptr, expert_ids_ptr,
                         ntp_ptr, num_rows, ldo,
                         K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                         JS: tl.constexpr):
    """out[slot, cols] = MXFP8 h[slot, :] @ W2[e] for the BM slots of one align block.

    Program (pid_m, pid_n) covers column groups j = pid_n*JS .. pid_n*JS+JS-1 of 128 columns in each
    half (split packing: byte j = column j | column j + N/2). JS=3 -> all 768 columns (h read once).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BM >= tl.load(ntp_ptr):
        return
    e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if e < 0:
        return
    HALF: tl.constexpr = N // 2
    BN: tl.constexpr = HALF // 3
    G: tl.constexpr = BK // 32
    rows = tl.load(sorted_ids_ptr + pid_m * BM + tl.arange(0, BM))
    rmask = rows < num_rows
    rows64 = tl.where(rmask, rows, 0).to(tl.int64)
    n0 = tl.arange(0, BN)
    w_base = w_ptr + e * (K * HALF)
    s_base = s_ptr + e * ((K // 32) * N)
    a0 = tl.zeros((BM, BN), dtype=tl.float32)
    a1 = tl.zeros((BM, BN), dtype=tl.float32)
    a2 = tl.zeros((BM, BN), dtype=tl.float32)
    a3 = tl.zeros((BM, BN), dtype=tl.float32)
    a4 = tl.zeros((BM, BN), dtype=tl.float32)
    a5 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        offs_g = k0 // 32 + tl.arange(0, G)
        a = tl.load(q_ptr + rows64[:, None] * K + offs_k[None, :], mask=rmask[:, None], other=0)
        a = a.to(tl.float8e4nv, bitcast=True)
        asc = tl.load(qs_ptr + rows64[:, None] * (K // 32) + offs_g[None, :],
                      mask=rmask[:, None], other=127)
        wrow = w_base + offs_k[:, None] * HALF
        for j in tl.static_range(JS):
            col = (pid_n * JS + j) * BN
            wb = tl.load(wrow + col + n0[None, :]).to(tl.int32)
            lo = _e2m1_to_e4m3(wb & 0xF)
            hi = _e2m1_to_e4m3(wb >> 4)
            sl = tl.load(s_base + offs_g[None, :] * N + (col + n0)[:, None])  # [BN, G]
            sh = tl.load(s_base + offs_g[None, :] * N + (HALF + col + n0)[:, None])
            if j == 0:
                a0 = tl.dot_scaled(a, asc, "e4m3", lo, sl, "e4m3", a0)
                a3 = tl.dot_scaled(a, asc, "e4m3", hi, sh, "e4m3", a3)
            elif j == 1:
                a1 = tl.dot_scaled(a, asc, "e4m3", lo, sl, "e4m3", a1)
                a4 = tl.dot_scaled(a, asc, "e4m3", hi, sh, "e4m3", a4)
            else:
                a2 = tl.dot_scaled(a, asc, "e4m3", lo, sl, "e4m3", a2)
                a5 = tl.dot_scaled(a, asc, "e4m3", hi, sh, "e4m3", a5)
    ty = out_ptr.dtype.element_ty
    m = rmask[:, None]
    for j in tl.static_range(JS):
        optr = out_ptr + rows64[:, None] * ldo + (pid_n * JS + j) * BN + n0[None, :]
        if j == 0:
            tl.store(optr, a0.to(ty), mask=m)
            tl.store(optr + HALF, a3.to(ty), mask=m)
        elif j == 1:
            tl.store(optr, a1.to(ty), mask=m)
            tl.store(optr + HALF, a4.to(ty), mask=m)
        else:
            tl.store(optr, a2.to(ty), mask=m)
            tl.store(optr + HALF, a5.to(ty), mask=m)


def dense_a8_cfg(m: int) -> dict:
    """Untuned defaults (phase 1 tunes them with bench/tune_a8.py; SW2_A8_CFG overrides)."""
    if A8_CFG_ENV:
        bm, bk, js, nw, ns = (int(v) for v in A8_CFG_ENV.split(","))
        return dict(BM=bm, BK=bk, JS=js, num_warps=nw, num_stages=ns)
    if m <= 2048:
        return dict(BM=32, BK=64, JS=3, num_warps=8, num_stages=2)
    return dict(BM=64, BK=64, JS=3, num_warps=8, num_stages=2)


_A8_CFGS = (dense_a8_cfg(1), dense_a8_cfg(1 << 30))


def relu2_mxfp8(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, clamp_scale: float) -> None:
    """x [S, K] bf16 (gate_up_output) -> q [S, K] uint8 (e4m3 bits), s [S, K/32] uint8 (E8M0)."""
    S, K = x.shape
    assert x.stride(1) == 1 and q.is_contiguous() and s.is_contiguous()
    assert q.shape == (S, K) and s.shape == (S, K // 32) and K % 256 == 0
    if S == 0:
        return
    BR, BC = 16, 256
    _relu2_mxfp8_kernel[(triton.cdiv(S, BR), K // BC)](
        x, q, s, S, x.stride(0), clamp_scale, 1.0 / clamp_scale, K=K, BR=BR, BC=BC, num_warps=4)


def dense_w2_a8(q, qs, W, Sc, out, sorted_ids, expert_ids, ntp, cfg):
    S, K = q.shape
    assert q.is_contiguous() and qs.is_contiguous() and out.stride(1) == 1
    _sw2_dense_a8_kernel[(expert_ids.numel(), 3 // cfg["JS"])](
        q, qs, W, Sc, out, sorted_ids, expert_ids, ntp, S, out.stride(0),
        K=K, N=N_OUT, BM=cfg["BM"], BK=cfg["BK"], JS=cfg["JS"], num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"])


def warmup_a8(W: torch.Tensor, Sc: torch.Tensor) -> None:
    """JIT-compile the ReLU^2+MXFP8 kernel and every A8 dense config at load time."""
    dev = W.device
    K = W.shape[1]
    x = torch.zeros((16, K), dtype=torch.bfloat16, device=dev)
    q = torch.empty((16, K), dtype=torch.uint8, device=dev)
    qs = torch.empty((16, K // 32), dtype=torch.uint8, device=dev)
    relu2_mxfp8(x, q, qs, 16.0)
    out = torch.empty((16, N_OUT), dtype=torch.bfloat16, device=dev)
    for cfg in _A8_CFGS:
        sid = torch.full((cfg["BM"],), 16, dtype=torch.int32, device=dev)
        eid = torch.zeros((1,), dtype=torch.int32, device=dev)
        ntp = torch.full((1,), cfg["BM"], dtype=torch.int32, device=dev)
        dense_w2_a8(q, qs, W, Sc, out, sid, eid, ntp, cfg)
    torch.cuda.synchronize(dev)
    logger.info("SW2_A8: W4A8 dense W2 for M > %d tokens (cfgs %s)", MAX_TOKENS, _A8_CFGS)


# ------------------------------------------------------------------ prefill fused ReLU^2 + MX quant + W2 (SW2_Q)
@triton.jit
def _relu2_mx_quant(x, clamp_scale, inv_clamp_scale, BM: tl.constexpr, BK: tl.constexpr,
                    QMODE: tl.constexpr):
    """x [BM, BK] W1 output -> (a, a_scale) for tl.dot_scaled. h = relu(bf16(c*tanh(x/c)))^2 in fp32.
    QMODE 8: e4m3, E = ceil(log2(amax/448)) (= relu2_mxfp8). QMODE 4: e2m1 RNE, E = ceil(log2(amax/6)),
    two codes per byte along k (low nibble = even k)."""
    x = x.to(tl.float32)
    c = (clamp_scale * tldevice.tanh(x * inv_clamp_scale)).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(c, 0.0)
    h = tl.reshape(r * r, (BM, BK // 32, 32))
    amax = tl.max(h, axis=2)
    if QMODE == 8:
        raw = tl.maximum(tl.math.div_rn(amax, 448.0), 1e-30)
    else:
        raw = tl.maximum(tl.math.div_rn(amax, 6.0), 1e-30)
    bits = (raw.to(tl.int32, bitcast=True) + 0x7FFFFF) & 0x7F800000
    inv = (0x7F000000 - bits).to(tl.float32, bitcast=True)  # exactly 2^-E
    y = tl.reshape(h * inv[:, :, None], (BM, BK))
    if QMODE == 8:
        a = y.to(tl.float8e4nv)
    else:
        # e2m1 codes 0..7 = 0, .5, 1, 1.5, 2, 3, 4, 6 (h >= 0); thresholds give round-to-nearest-even
        code = ((y > 0.25).to(tl.int32) + (y >= 0.75).to(tl.int32) + (y > 1.25).to(tl.int32)
                + (y >= 1.75).to(tl.int32) + (y > 2.5).to(tl.int32) + (y >= 3.5).to(tl.int32)
                + (y > 5.0).to(tl.int32))
        ev, od = tl.split(tl.reshape(code, (BM, BK // 2, 2)))
        a = (ev | (od << 4)).to(tl.uint8)
    return a, (bits >> 23).to(tl.uint8)


@triton.jit(do_not_specialize=["num_rows"])
def _sw2_dense_q_kernel(h_ptr, w_ptr, s_ptr, out_ptr, sorted_ids_ptr, expert_ids_ptr, ntp_ptr,
                        num_rows, ldh, ldo, clamp_scale, inv_clamp_scale,
                        K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                        QMODE: tl.constexpr, FMT: tl.constexpr):
    """out[slot, :] = MX(relu2(h[slot, :])) @ W2[e] for the BM slots of one align block (all N columns),
    h_ptr = W1 output (bf16). Native block-scaled MMA: e4m3 x e4m3 (weights widened, exact) for QMODE 8,
    e2m1 x e2m1 (weights re-paired along k) for QMODE 4."""
    pid_m = tl.program_id(0)
    if pid_m * BM >= tl.load(ntp_ptr):
        return
    e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if e < 0:
        return
    HALF: tl.constexpr = N // 2
    BN: tl.constexpr = HALF // 3
    G: tl.constexpr = BK // 32
    rows = tl.load(sorted_ids_ptr + pid_m * BM + tl.arange(0, BM))
    rmask = rows < num_rows
    rows64 = tl.where(rmask, rows, 0).to(tl.int64)
    n0 = tl.arange(0, BN)
    w_base = w_ptr + e * (K * HALF)
    s_base = s_ptr + e * ((K // 32) * N)
    a0 = tl.zeros((BM, BN), dtype=tl.float32)
    a1 = tl.zeros((BM, BN), dtype=tl.float32)
    a2 = tl.zeros((BM, BN), dtype=tl.float32)
    a3 = tl.zeros((BM, BN), dtype=tl.float32)
    a4 = tl.zeros((BM, BN), dtype=tl.float32)
    a5 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        offs_g = k0 // 32 + tl.arange(0, G)
        x = tl.load(h_ptr + rows64[:, None] * ldh + offs_k[None, :], mask=rmask[:, None], other=0.0)
        a, asc = _relu2_mx_quant(x, clamp_scale, inv_clamp_scale, BM, BK, QMODE)
        wrow = w_base + offs_k[:, None] * HALF
        for j in tl.static_range(3):
            wb = tl.load(wrow + j * BN + n0[None, :]).to(tl.int32)
            if QMODE == 8:
                lo = _e2m1_to_e4m3(wb & 0xF)
                hi = _e2m1_to_e4m3(wb >> 4)
            else:
                ev, od = tl.split(tl.permute(tl.reshape(wb, (BK // 2, 2, BN)), (0, 2, 1)))
                lo = ((ev & 0xF) | ((od & 0xF) << 4)).to(tl.uint8)
                hi = ((ev >> 4) | (od & 0xF0)).to(tl.uint8)
            sl = tl.load(s_base + offs_g[None, :] * N + (j * BN + n0)[:, None])  # [BN, G]
            sh = tl.load(s_base + offs_g[None, :] * N + (HALF + j * BN + n0)[:, None])
            if j == 0:
                a0 = tl.dot_scaled(a, asc, FMT, lo, sl, FMT, a0)
                a3 = tl.dot_scaled(a, asc, FMT, hi, sh, FMT, a3)
            elif j == 1:
                a1 = tl.dot_scaled(a, asc, FMT, lo, sl, FMT, a1)
                a4 = tl.dot_scaled(a, asc, FMT, hi, sh, FMT, a4)
            else:
                a2 = tl.dot_scaled(a, asc, FMT, lo, sl, FMT, a2)
                a5 = tl.dot_scaled(a, asc, FMT, hi, sh, FMT, a5)
    optr = out_ptr + rows64[:, None] * ldo + n0[None, :]
    m = rmask[:, None]
    ty = out_ptr.dtype.element_ty
    tl.store(optr, a0.to(ty), mask=m)
    tl.store(optr + BN, a1.to(ty), mask=m)
    tl.store(optr + 2 * BN, a2.to(ty), mask=m)
    tl.store(optr + HALF, a3.to(ty), mask=m)
    tl.store(optr + HALF + BN, a4.to(ty), mask=m)
    tl.store(optr + HALF + 2 * BN, a5.to(ty), mask=m)


def dense_q_cfg(m: int, qmode: int = 0) -> dict:
    if Q_CFG_ENV:
        bm, bk, nw, ns = (int(v) for v in Q_CFG_ENV.split(","))
        return dict(BM=bm, BK=bk, num_warps=nw, num_stages=ns)
    if m <= 2048:
        return dict(BM=32, BK=128, num_warps=8, num_stages=2)
    return dict(BM=64, BK=128, num_warps=8, num_stages=2)


_Q_CFGS = (dense_q_cfg(1), dense_q_cfg(1 << 30))


def dense_w2_q(h, W, Sc, out, sorted_ids, expert_ids, ntp, cfg, clamp, qmode):
    S, K = h.shape
    assert h.stride(1) == 1 and out.stride(1) == 1 and qmode in (4, 8)
    _sw2_dense_q_kernel[(expert_ids.numel(),)](
        h, W, Sc, out, sorted_ids, expert_ids, ntp, S, h.stride(0), out.stride(0),
        float(clamp), 1.0 / float(clamp), K=K, N=N_OUT, BM=cfg["BM"], BK=cfg["BK"], QMODE=qmode, FMT="e4m3" if qmode == 8 else "e2m1",
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])


def warmup_q(W: torch.Tensor, Sc: torch.Tensor) -> None:
    dev = W.device
    K = W.shape[1]
    h = torch.zeros((16, K), dtype=torch.bfloat16, device=dev)
    out = torch.empty((16, N_OUT), dtype=torch.bfloat16, device=dev)
    for cfg in _Q_CFGS:
        sid = torch.full((cfg["BM"],), 16, dtype=torch.int32, device=dev)
        eid = torch.zeros((1,), dtype=torch.int32, device=dev)
        ntp = torch.full((1,), cfg["BM"], dtype=torch.int32, device=dev)
        dense_w2_q(h, W, Sc, out, sid, eid, ntp, cfg, 16.0, QMODE)
    torch.cuda.synchronize(dev)
    logger.info("SW2_Q=%d: fused ReLU^2 + MX quant + W2 for M > %d tokens (cfgs %s)", QMODE, MAX_TOKENS, _Q_CFGS)


# ------------------------------------------------------------------ sparse path (CUDA)
def _start_stats(device):
    global _stats
    _stats = torch.zeros(3, dtype=torch.int64, device=device)

    def loop():
        while True:
            time.sleep(30)
            s = _stats.cpu().tolist()
            if s[1]:
                logger.info("sparse_w2 stats: rows read %.4f of dense, slots %d", s[0] / s[1], s[2])

    threading.Thread(target=loop, daemon=True, name="sw2_stats").start()


def sparse_w2_sum(h, W, Sc, topk_weights, topk_ids, output, sorted_ids, expert_ids, ntp,
                  align_bs=ALIGN_BS, ksplit=None):
    """output[M, N] = sum_j topk_weights[:, j] * (h[slot] @ W2[e]) over valid slots."""
    S, K = h.shape
    M, topk = topk_ids.shape
    assert S == M * topk and h.stride(1) == 1 and output.stride(1) == 1
    assert topk_weights.dtype == torch.float32 and topk_ids.dtype == torch.int32
    if ksplit is None:
        ksplit = ksplit_for(M)
    P = torch.empty((ksplit, S, N_OUT), dtype=torch.float32, device=h.device)
    stream = torch.cuda.current_stream(h.device).cuda_stream
    if STATS and _stats is None:
        _start_stats(h.device)
    lib = _lib()
    nblocks = min(S, expert_ids.numel())
    rc = lib.sw2_sparse_launch(h.data_ptr(), h.stride(0), sorted_ids.data_ptr(),
                               expert_ids.data_ptr(), ntp.data_ptr(), align_bs, W.data_ptr(),
                               Sc.data_ptr(), is_packed(Sc), P.data_ptr(), S, K, ksplit, nblocks, TEAMS,
                               _stats.data_ptr() if _stats is not None else None, stream)
    if rc != 0:
        raise RuntimeError(f"sw2_sparse_launch failed: {rc}")
    rc = lib.sw2_reduce_launch(P.data_ptr(), S, ksplit, topk_weights.data_ptr(),
                               topk_ids.data_ptr(), M, topk, output.data_ptr(), output.stride(0),
                               stream)
    if rc != 0:
        raise RuntimeError(f"sw2_reduce_launch failed: {rc}")
    return output
