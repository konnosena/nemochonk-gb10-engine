# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
#
# dev: Gated DeltaProduct prefill for GB10 (sm_121), without the
# Householder steps expanded in memory.
#
# Portions are adapted from flash-linear-attention, as vendored in
# vllm/third_party/flash_linear_attention (MIT license):
#   Copyright (c) 2023-2025, Songlin Yang, Yu Zhang (see LICENSES/MIT-flash-linear-attention.txt)
# namely the 16x16 forward substitution and 64x64 merge of solve_tril.py, the
# WY recompute of wy_fast.py, the state recurrence of chunk_delta_h.py and the
# output of chunk_o.py. Their per-step arithmetic (BF16 operands, FP32
# accumulation, FP32 state) is kept.
"""One kernel per (value block, head, sequence) that walks its sequence in
the 64-step chunks of the gated delta rule on the token's Householder steps
(step 3t + j is update j of token t): the chunk boundaries and the BF16
rounding points are those of the vendored FLA kernels on the expanded steps,
but the steps are never expanded in memory.

Per chunk it reads q, k, v, the decay logits and the beta logits of the raw
(post-conv) projections, computes the gates, the q/k L2 norms, the WY factors
(T = (I + A)^-1, w = T k~, u = T v~), the new values, the outputs of the real
tokens only (no output for the 2 q-zero steps of each token), and carries the
state in registers. Nothing is written but the outputs and the final state.

The state of sequence n is read from and written back to row
`state_indices[n]` of the pool (zero if `has_initial_state[n]` is false); rows
< 0 are skipped.
"""

import os

import torch

from vllm.triton_utils import tl, tldevice, triton

ENABLED = os.environ.get("VLLM_ML5_GDP_WY", "0") == "1"
# Value block per program and warps; tuned on GB10.
_BV = int(os.environ.get("VLLM_ML5_GDP_WY_BV", "64") or 64)
_WARPS = int(os.environ.get("VLLM_ML5_GDP_WY_WARPS", "4") or 4)
_STAGES = int(os.environ.get("VLLM_ML5_GDP_WY_STAGES", "1") or 1)
# 0: forward substitution as FLA's solve_tril (outputs within 0.1% of FLA's BF16
# values); 1: (I - N)(I + N^2)(I + N^4)(I + N^8), faster, ~4% of BF16 values differ.
_SOLVE = int(os.environ.get("VLLM_ML5_GDP_WY_SOLVE", "0"))
# Precision of the FP32 dots of the triangular solve ("ieee" as FLA_TRIL_PRECISION).
_PREC = os.environ.get("VLLM_ML5_GDP_WY_PREC", "ieee")
# Two kernels (parallel T / q k^T prep, then the recurrence) for batches of at
# most _SPLIT_MAX_SEQS sequences, where one program per head and value block
# leaves SMs idle (GB10: 4.5 vs 6.0 ms at 8192 tokens); one fused kernel
# otherwise (2 x 4096: 3.2 vs 3.8 ms). VLLM_ML5_GDP_WY_SPLIT=0/1 forces.
_SPLIT = int(os.environ.get("VLLM_ML5_GDP_WY_SPLIT", "-1"))
_SPLIT_MAX_SEQS = int(os.environ.get("VLLM_ML5_GDP_WY_SPLIT_MAX_SEQS", "1"))
_PREP_WARPS = int(os.environ.get("VLLM_ML5_GDP_WY_PREP_WARPS", "4"))
_RECUR_WARPS = int(os.environ.get("VLLM_ML5_GDP_WY_RECUR_WARPS", "4"))
_RBV = int(os.environ.get("VLLM_ML5_GDP_WY_RBV", "32"))
# round 8: software-pipelining depth of the split kernels' loops (1 = as before)
_RECUR_STAGES = int(os.environ.get("VLLM_ML5_GDP_WY_RECUR_STAGES", "1"))
# round 10: chunk c + 1's loads issued before chunk c's math in the recurrent kernel
_RECUR_PF = os.environ.get("VLLM_ML5_GDP_WY_RECUR_PF", "0") == "1"
# round 10: with the conv fused and the CUDA prep, the (prefetching) recurrent kernel convolves
# v / q itself from the raw rows (same post-conv bits); the prep kernel skips v / the post q store
_VCONV = os.environ.get("VLLM_ML5_GDP_WY_VCONV", "0") == "1"
_RECUR_WARPS_PF = int(os.environ.get("VLLM_ML5_GDP_WY_RECUR_WARPS_PF", "8"))
_RECUR_PF_MAXN = int(os.environ.get("VLLM_ML5_GDP_WY_RECUR_PF_MAXN", "1"))
_RECUR_STAGES_PF = int(os.environ.get("VLLM_ML5_GDP_WY_RECUR_STAGES_PF", "1"))
_PF_TM = os.environ.get("VLLM_ML5_GDP_WY_PF_TM", "1") == "1"
_PF_MQ = os.environ.get("VLLM_ML5_GDP_WY_PF_MQ", "1") == "1"
_QCONV = os.environ.get("VLLM_ML5_GDP_WY_QCONV", "0") == "1"
_PREP_STAGES = int(os.environ.get("VLLM_ML5_GDP_WY_PREP_STAGES", "1"))
# Prefills with fewer tokens stay on the FLA path.
MIN_TOKENS = int(os.environ.get("VLLM_ML5_GDP_WY_MIN_TOKENS", "1") or 1)
_BT = 64  # steps per chunk, as FLA_CHUNK_SIZE
# round 5: VLLM_ML5_GDP_WY_CKPT=1 -> this prefill also emits the align-mode prefix-cache checkpoint
# states (the state after a 64-token-aligned offset of a sequence's query, into a row of a small buffer that
# MambaPrefillCheckpointExporter copies into the checkpoint slot), so the scheduler no longer ends a prefill chunk
# at the last cacheable block boundary (no separate remainder step).
CKPT = os.environ.get("VLLM_ML5_GDP_WY_CKPT", "0") == "1"
_DEBUG_FILL = os.environ.get("VLLM_ML5_GDP_WY_DEBUG_FILL", "0") == "1"
# round 7: gdp.py hands the raw (pre-conv) projections and the conv filter / states (conv=...):
# the prep kernel computes the width-4 causal conv1d + SiLU of q / k / v with the arithmetic of
# _causal_conv1d_fwd_kernel (bit-identical bf16) and stores it for the recurrent kernel; conv_state_update then writes
# the new conv states.
CONV_FUSE = os.environ.get("VLLM_ML5_GDP_CONV_FUSE", "0") == "1"
# round 9: VLLM_ML5_GDP_WY_CPREP=1 -> with the conv fused, phase 1 (conv + T + M) runs as one CUDA
# kernel (wyp/_wyp_C.so) instead of _gdp_wy_prep_kernel: same post-conv rows (bit-identical), T / M within fp32
# rounding (reduction orders), ~memory-bound.
CPREP = os.environ.get("VLLM_ML5_GDP_WY_CPREP", "0") == "1"
_LIBWYP = None


def _libwyp():
    global _LIBWYP
    if _LIBWYP is None:
        import ctypes
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "wyp", "_wyp_C.so"))
        vp, i, f, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_longlong
        lib.wyp_launch.argtypes = [vp, vp, vp, ll, vp, vp, vp, ll, vp, vp, vp, ll, ll, ll, vp, vp, vp, i,
                                   vp, ll, i, vp, ll, i, vp, vp, f, i, f, vp, vp, vp, ll, vp, vp, i, i, vp, ll, ll, vp]
        lib.wyp_launch.restype = i
        _LIBWYP = lib
    return _LIBWYP


# round 10: VLLM_ML5_GDP_WY_CUDA_RECUR=1 -> with CPREP, phase 2 (the recurrent chunk loop, v conv
# included) runs as one CUDA kernel (wyp/_wyr_C.so, the state in MMA accumulators, cp.async prefetch of the next
# chunk) instead of _gdp_wy_recur(_pf)_kernel: same formulas and bf16 roundings, fp32 reduction orders differ.
_CUDA_RECUR = os.environ.get("VLLM_ML5_GDP_WY_CUDA_RECUR", "0") == "1"
# _CR_KCONV / _CR_QCONV (default off: the in-kernel convs cost more MUFU time than the traffic they save): the k / q
# convs also run in the recurrent kernel (raw rows + 3-token halo), so the prep stores no
# post-conv k / q rows (~200 MB less traffic per 8K-token layer call)
_CR_KCONV = os.environ.get("VLLM_ML5_GDP_WY_CR_KCONV", "0") == "1"
_CR_QCONV = os.environ.get("VLLM_ML5_GDP_WY_CR_QCONV", "0") == "1"
_LIBWYR = None


def _libwyr():
    global _LIBWYR
    if _LIBWYR is None:
        import ctypes
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "wyp", "_wyr_C.so"))
        vp, i, f, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_longlong
        lib.wyr_launch.argtypes = [vp, ll, vp, ll, vp, vp, vp, ll, vp, vp, vp, ll, vp, vp, vp, ll, ll, ll, vp, ll, i,
                                   vp, ll, i, vp, vp, f, i, f, f, vp, ll, vp, vp, vp, ll, ll, vp, vp, vp, i, vp, vp,
                                   ll, ll, i, i, vp, ll, ll, vp]
        lib.wyr_launch.restype = i
        _LIBWYR = lib
    return _LIBWYR
_CONV_LOGGED = False
# round 11: VLLM_ML5_GDP_CONV_FUSE_SPEC=1 (default) -> the conv-fused WY prefill (and with it the CUDA
# prep / CUDA recurrent kernels) also runs when speculative decoding gives the conv state 3 + num_spec slots: as
# causal_conv1d_fn (state_len = width - 1), a prefill reads its history from slots 0..2 and writes its last three
# inputs there, so the longer state needs no other change. Before, spec decoding sent every prefill to
# causal_conv1d_fn + the Triton WY kernels (+150 ms at 9100 tokens).
CONV_FUSE_SPEC = os.environ.get("VLLM_ML5_GDP_CONV_FUSE_SPEC", "1") == "1"
_DEBUG_KEEP = None  # tests: a dict that receives the split variant's scratch tensors
# Diagnostics: keep the FLA path, also run this kernel on a copy and log the difference.
SHADOW = os.environ.get("VLLM_ML5_GDP_WY_SHADOW", "0") == "1"
_SHADOW_LEFT = [int(os.environ.get("VLLM_ML5_GDP_WY_SHADOW_N", "400"))]


@triton.jit
def _gate(d, a_log, dt_bias, lower_bound, HAS_LB: tl.constexpr):
    # as compute_log_decay: -exp(A_log) * F.softplus(decay + dt_bias), with
    # torch's accurate expf / log1pf
    x = d + dt_bias
    sp = tl.where(x <= 20.0, tldevice.log1p(tldevice.exp(x)), x)
    g = -tldevice.exp(a_log) * sp
    if HAS_LB:
        g = tl.maximum(g, lower_bound)
    return g


@triton.jit
def _conv_tile(x_ptr, sx, w_ptr, sw, s_ptr, s_dim, s_tok, has, bos, tok, valid, rel,
               R: tl.constexpr, C: tl.constexpr):
    """silu(width-4 causal depthwise conv) of tokens `tok` [R] (in-sequence index, `valid` mask) of the sequence
    whose first row is `bos`, at columns `rel` [R, C] of the raw projections: x_ptr / w_ptr / s_ptr are the bases of
    the raw rows (stride sx), of the filter (rows of stride sw) and of the sequence's conv-state row (strides
    s_dim / s_tok; slot 3 + src holds token src < 0 when `has`).
    As _causal_conv1d_fwd_kernel: fp32 products accumulated in tap order from zero, x / (1 + exp(-x)), bf16."""
    acc = tl.zeros([R, C], dtype=tl.float32)
    for j in tl.static_range(4):
        src = tok - 3 + j
        in_x = valid & (src >= 0)
        xv = tl.load(x_ptr + (bos + src.to(tl.int64))[:, None] * sx + rel, mask=in_x[:, None], other=0.0)
        in_s = valid & (src < 0) & (has != 0)
        sv = tl.load(s_ptr + rel * s_dim + (3 + src)[:, None] * s_tok, mask=in_s[:, None], other=0.0)
        xv = tl.where(in_s[:, None], sv, xv)
        wv = tl.load(w_ptr + rel * sw + j)
        acc += xv.to(tl.float32) * wv.to(tl.float32)
    acc = acc / (1 + tl.exp(-acc))
    return acc.to(x_ptr.dtype.element_ty)


@triton.jit
def _conv_state_update_kernel(x_ptr, sx, s_ptr, s_row, s_dim, s_tok, sidx_ptr, has_ptr, cu_ptr, dim,
                              BLOCK: tl.constexpr):
    """New conv state of sequence n (as _causal_conv1d_fwd_kernel's chunk-0 program): slot i holds token
    seqlen - 3 + i, from the raw rows, or for a negative index the old slot (has) / zero."""
    n = tl.program_id(0)
    row = tl.load(sidx_ptr + n).to(tl.int64)
    if row >= 0:
        bos = tl.load(cu_ptr + n).to(tl.int64)
        T = (tl.load(cu_ptr + n + 1) - tl.load(cu_ptr + n)).to(tl.int32)
        has = tl.load(has_ptr + n).to(tl.int32)
        ch = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        cm = ch < dim
        base = s_ptr + row * s_row + ch * s_dim
        src0 = T - 3
        src1 = T - 2
        src2 = T - 1
        v0 = tl.where(src0 >= 0, tl.load(x_ptr + (bos + src0) * sx + ch, mask=cm & (src0 >= 0), other=0.0),
                      tl.load(base + (3 + src0) * s_tok, mask=cm & (src0 < 0) & (has != 0), other=0.0))
        v1 = tl.where(src1 >= 0, tl.load(x_ptr + (bos + src1) * sx + ch, mask=cm & (src1 >= 0), other=0.0),
                      tl.load(base + (3 + src1) * s_tok, mask=cm & (src1 < 0) & (has != 0), other=0.0))
        v2 = tl.where(src2 >= 0, tl.load(x_ptr + (bos + src2) * sx + ch, mask=cm & (src2 >= 0), other=0.0),
                      tl.load(base + (3 + src2) * s_tok, mask=cm & (src2 < 0) & (has != 0), other=0.0))
        tl.debug_barrier()
        tl.store(base, v0, mask=cm)
        tl.store(base + s_tok, v1, mask=cm)
        tl.store(base + 2 * s_tok, v2, mask=cm)


def conv_state_update(x: torch.Tensor, conv_state: torch.Tensor, state_indices: torch.Tensor,
                      has_initial_state: torch.Tensor, cu_seqlens: torch.Tensor) -> None:
    """x [T, dim] raw conv inputs (unit column stride), conv_state [rows, dim, >= 3]. Run after the prefill
    kernels (they read the old states)."""
    N = cu_seqlens.numel() - 1
    assert state_indices.is_contiguous()
    dim = x.shape[1]
    has = has_initial_state.view(torch.uint8) if has_initial_state.dtype == torch.bool else has_initial_state
    if N > 0:
        _conv_state_update_kernel[(N, triton.cdiv(dim, 1024))](
            x, x.stride(0), conv_state, conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
            state_indices, has, cu_seqlens, dim, BLOCK=1024, num_warps=4)


@triton.jit
def _load_steps(
    k_ptr, v_ptr, b_ptr, d_ptr, bos, T, s0, sk, sv, sb, sd, h, iv,
    a_log, dt_bias, lower_bound, eps,
    NH: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    HAS_LB: tl.constexpr, ROWS: tl.constexpr = 16, LOAD_V: tl.constexpr = True,
    kw_ptr=None, ks_ptr=None, sw=0, s_dim=0, s_tok=0, has=0, pk_ptr=None, sp=0,
    CONV: tl.constexpr = False,
):
    """Steps s0..s0+ROWS-1 of the sequence: normalized k (bf16), v (bf16), beta,
    step log decay (the token's at its first step, else 0), validity, step."""
    o_i = tl.arange(0, ROWS)
    s = s0 + o_i
    tok = s // NH
    j = s % NH
    valid = tok < T
    t64 = bos + tok.to(tl.int64)
    o_k = tl.arange(0, K)
    if CONV:
        # k_ptr = raw k: conv here, store for the recurrent kernel (pk_ptr, row stride sp)
        rel = (h * NH * K) + j[:, None] * K + o_k[None, :]
        kc = _conv_tile(k_ptr, sk, kw_ptr, sw, ks_ptr, s_dim, s_tok, has, bos, tok, valid, rel, ROWS, K)
        tl.store(pk_ptr + t64[:, None] * sp + rel, kc, mask=valid[:, None])
        b_k = kc.to(tl.float32)
    else:
        p_k = k_ptr + t64[:, None] * sk + (h * NH * K) + j[:, None] * K + o_k[None, :]
        b_k = tl.load(p_k, mask=valid[:, None], other=0.0).to(tl.float32)
    rs = tl.rsqrt(tl.sum(b_k * b_k, 1) + eps)
    kn = (b_k * rs[:, None]).to(k_ptr.dtype.element_ty)
    if LOAD_V:
        o_v = iv * BV + tl.arange(0, BV)
        p_v = v_ptr + t64[:, None] * sv + (h * NH * V) + j[:, None] * V + o_v[None, :]
        b_v = tl.load(p_v, mask=valid[:, None], other=0.0)
    else:
        b_v = kn
    bl = tl.load(b_ptr + t64 * sb + h * NH + j, mask=valid, other=0.0).to(tl.float32)
    # as torch's float sigmoid: 1 / (1 + exp(-x))
    beta = tl.where(valid, tl.math.div_rn(1.0, 1.0 + tldevice.exp(-bl)), 0.0)
    first = valid & (j == 0)
    d = tl.load(d_ptr + t64 * sd + h, mask=first, other=0.0).to(tl.float32)
    g = tl.where(first, _gate(d, a_log, dt_bias, lower_bound, HAS_LB), 0.0)
    return kn, b_v, beta, g, valid, s


@triton.jit
def _chunk_cumsum(d_ptr, bos, T, s0, sd, h, a_log, dt_bias, lower_bound,
                  NH: tl.constexpr, BT: tl.constexpr, HAS_LB: tl.constexpr):
    """In-chunk cumulative log decays of the 64 steps (one 64-wide cumsum, as
    FLA's chunk_local_cumsum), and their 16-step blocks."""
    o_t = tl.arange(0, BT)
    s = s0 + o_t
    tok = s // NH
    first = (tok < T) & (s % NH == 0)
    d = tl.load(d_ptr + (bos + tok.to(tl.int64)) * sd + h, mask=first, other=0.0).to(tl.float32)
    G = tl.cumsum(tl.where(first, _gate(d, a_log, dt_bias, lower_bound, HAS_LB), 0.0), 0)
    o_i = tl.arange(0, 16)
    G1 = tl.sum(tl.where(o_t[None, :] == o_i[:, None], G[None, :], 0.0), 1)
    G2 = tl.sum(tl.where(o_t[None, :] == o_i[:, None] + 16, G[None, :], 0.0), 1)
    G3 = tl.sum(tl.where(o_t[None, :] == o_i[:, None] + 32, G[None, :], 0.0), 1)
    G4 = tl.sum(tl.where(o_t[None, :] == o_i[:, None] + 48, G[None, :], 0.0), 1)
    g_last = tl.sum(tl.where(o_t == BT - 1, G, 0.0), 0)
    return G1, G2, G3, G4, g_last


@triton.jit
def _gram(ka, kb, ga, gb, ba, DIAG: tl.constexpr):
    """beta_a * exp(g_a - g_b) * ka kb^T, strictly lower on the diagonal."""
    A = tl.dot(ka, tl.trans(kb))
    A = A * tl.exp(ga[:, None] - gb[None, :])
    A = A * ba[:, None]
    if DIAG:
        o_i = tl.arange(0, 16)
        A = tl.where(o_i[:, None] > o_i[None, :], A, 0.0)
    return A


@triton.jit
def _inv_unit_lower(N, m_I, PREC: tl.constexpr):
    N2 = tl.dot(N, N, input_precision=PREC)
    N4 = tl.dot(N2, N2, input_precision=PREC)
    N8 = tl.dot(N4, N4, input_precision=PREC)
    P = tl.dot(m_I.to(tl.float32) - N, m_I.to(tl.float32) + N2, input_precision=PREC)
    P = tl.dot(P, m_I.to(tl.float32) + N4, input_precision=PREC)
    P = tl.dot(P, m_I.to(tl.float32) + N8, input_precision=PREC)
    return P


@triton.jit
def _gdp_wy_fwd_kernel(
    q_ptr, k_ptr, v_ptr, d_ptr, b_ptr, a_log_ptr, dt_bias_ptr, o_ptr,
    st_ptr, sidx_ptr, has_ptr, cu_ptr,
    sq, sk, sv, sd, sb, so, st_row, st_head,
    lower_bound, scale, eps,
    ck_ptr, ckst_ptr, ck_row, ck_head,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NH: tl.constexpr,
    BT: tl.constexpr, BV: tl.constexpr, HAS_LB: tl.constexpr, SOLVE: tl.constexpr,
    SKIP: tl.constexpr = 0,
    PREC: tl.constexpr = "ieee",
):
    iv = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.program_id(2)
    bos = tl.load(cu_ptr + n).to(tl.int64)
    eos = tl.load(cu_ptr + n + 1).to(tl.int64)
    T = (eos - bos).to(tl.int32)
    row = tl.load(sidx_ptr + n).to(tl.int64)
    if row >= 0:
        has = tl.load(has_ptr + n)
        a_log = tl.load(a_log_ptr + h).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + h).to(tl.float32)
        o_k = tl.arange(0, K)
        o_v = iv * BV + tl.arange(0, BV)
        o_i = tl.arange(0, 16)
        o_r = tl.arange(0, 32)
        m_I = o_i[:, None] == o_i[None, :]
        p_s = st_ptr + row * st_row + h * st_head + o_v[:, None] * K + o_k[None, :]
        S = tl.load(p_s).to(tl.float32)
        S = tl.where(has != 0, S, 0.0)
        ck_c = tl.load(ck_ptr + n)  # runtime (-1: none), so checkpoints add no specialization
        NT = tl.cdiv(T * NH, BT)
        for c in range(0, NT):
            s0 = c * BT
            k1, v1, b1, g1, m1, t1 = _load_steps(
                k_ptr, v_ptr, b_ptr, d_ptr, bos, T, s0 + 0, sk, sv, sb, sd, h, iv,
                a_log, dt_bias, lower_bound, eps, NH, K, V, BV, HAS_LB)
            k2, v2, b2, g2, m2, t2 = _load_steps(
                k_ptr, v_ptr, b_ptr, d_ptr, bos, T, s0 + 16, sk, sv, sb, sd, h, iv,
                a_log, dt_bias, lower_bound, eps, NH, K, V, BV, HAS_LB)
            k3, v3, b3, g3, m3, t3 = _load_steps(
                k_ptr, v_ptr, b_ptr, d_ptr, bos, T, s0 + 32, sk, sv, sb, sd, h, iv,
                a_log, dt_bias, lower_bound, eps, NH, K, V, BV, HAS_LB)
            k4, v4, b4, g4, m4, t4 = _load_steps(
                k_ptr, v_ptr, b_ptr, d_ptr, bos, T, s0 + 48, sk, sv, sb, sd, h, iv,
                a_log, dt_bias, lower_bound, eps, NH, K, V, BV, HAS_LB)
            # in-chunk cumulative log decays of the steps
            g1, g2, g3, g4, g_last = _chunk_cumsum(
                d_ptr, bos, T, s0, sd, h, a_log, dt_bias, lower_bound, NH, BT, HAS_LB)

            # A = beta * exp(g_i - g_j) * k_i k_j^T (strictly lower), as 16x16 blocks
            A11 = _gram(k1, k1, g1, g1, b1, True)
            A22 = _gram(k2, k2, g2, g2, b2, True)
            A33 = _gram(k3, k3, g3, g3, b3, True)
            A44 = _gram(k4, k4, g4, g4, b4, True)
            A21 = _gram(k2, k1, g2, g1, b2, False)
            A31 = _gram(k3, k1, g3, g1, b3, False)
            A32 = _gram(k3, k2, g3, g2, b3, False)
            A41 = _gram(k4, k1, g4, g1, b4, False)
            A42 = _gram(k4, k2, g4, g2, b4, False)
            A43 = _gram(k4, k3, g4, g3, b4, False)

            # (I + A)^-1 of the diagonal blocks
            Ai11, Ai22, Ai33, Ai44 = _inv_unit_lower4(A11, A22, A33, A44, m_I, SOLVE, PREC)
            # ... and the off-diagonal merge
            if (SKIP & 2) != 0:
                Ai11 = m_I.to(tl.float32)
                Ai22 = Ai11
                Ai33 = Ai11
                Ai44 = Ai11
                A21 = A21 * 0.0
                A31 = A21
                A32 = A21
                A41 = A21
                A42 = A21
                A43 = A21
            Ai21 = -tl.dot(tl.dot(Ai22, A21, input_precision=PREC), Ai11, input_precision=PREC)
            Ai32 = -tl.dot(tl.dot(Ai33, A32, input_precision=PREC), Ai22, input_precision=PREC)
            Ai43 = -tl.dot(tl.dot(Ai44, A43, input_precision=PREC), Ai33, input_precision=PREC)
            Ai31 = -tl.dot(
                Ai33,
                tl.dot(A31, Ai11, input_precision=PREC) + tl.dot(A32, Ai21, input_precision=PREC),
                input_precision=PREC,
            )
            Ai42 = -tl.dot(
                Ai44,
                tl.dot(A42, Ai22, input_precision=PREC) + tl.dot(A43, Ai32, input_precision=PREC),
                input_precision=PREC,
            )
            Ai41 = -tl.dot(
                Ai44,
                tl.dot(A41, Ai11, input_precision=PREC)
                + tl.dot(A42, Ai21, input_precision=PREC)
                + tl.dot(A43, Ai31, input_precision=PREC),
                input_precision=PREC,
            )
            dt = k1.dtype
            Ai11 = Ai11.to(dt)
            Ai22 = Ai22.to(dt)
            Ai33 = Ai33.to(dt)
            Ai44 = Ai44.to(dt)
            Ai21 = Ai21.to(dt)
            Ai31 = Ai31.to(dt)
            Ai32 = Ai32.to(dt)
            Ai41 = Ai41.to(dt)
            Ai42 = Ai42.to(dt)
            Ai43 = Ai43.to(dt)

            # WY factors: w = T (beta exp(g) k), u = T (beta v), in bf16 as FLA stores them
            kb1 = (k1 * b1[:, None] * tl.exp(g1)[:, None]).to(dt)
            kb2 = (k2 * b2[:, None] * tl.exp(g2)[:, None]).to(dt)
            kb3 = (k3 * b3[:, None] * tl.exp(g3)[:, None]).to(dt)
            kb4 = (k4 * b4[:, None] * tl.exp(g4)[:, None]).to(dt)
            vb1 = (v1 * b1[:, None]).to(dt)
            vb2 = (v2 * b2[:, None]).to(dt)
            vb3 = (v3 * b3[:, None]).to(dt)
            vb4 = (v4 * b4[:, None]).to(dt)

            Sb = S.to(dt)
            # new values v' = u - w S^T
            w1 = tl.dot(Ai11, kb1).to(dt)
            u1 = tl.dot(Ai11, vb1).to(dt)
            n1 = u1.to(tl.float32) - tl.dot(w1, tl.trans(Sb))
            w2 = tl.dot(Ai22, kb2, tl.dot(Ai21, kb1)).to(dt)
            u2 = tl.dot(Ai22, vb2, tl.dot(Ai21, vb1)).to(dt)
            n2 = u2.to(tl.float32) - tl.dot(w2, tl.trans(Sb))
            w3 = tl.dot(Ai33, kb3, tl.dot(Ai32, kb2, tl.dot(Ai31, kb1))).to(dt)
            u3 = tl.dot(Ai33, vb3, tl.dot(Ai32, vb2, tl.dot(Ai31, vb1))).to(dt)
            n3 = u3.to(tl.float32) - tl.dot(w3, tl.trans(Sb))
            w4 = tl.dot(Ai44, kb4, tl.dot(Ai43, kb3, tl.dot(Ai42, kb2, tl.dot(Ai41, kb1)))).to(dt)
            u4 = tl.dot(Ai44, vb4, tl.dot(Ai43, vb3, tl.dot(Ai42, vb2, tl.dot(Ai41, vb1)))).to(dt)
            n4 = u4.to(tl.float32) - tl.dot(w4, tl.trans(Sb))
            nb1 = n1.to(dt)
            nb2 = n2.to(dt)
            nb3 = n3.to(dt)
            nb4 = n4.to(dt)

            if (SKIP & 1) == 0:
                # outputs of the chunk's real tokens (each reads the state after its last step)
                # tokens whose last step 3t + 2 falls in this chunk
                t_lo = s0 // NH
                t_hi = (s0 + BT - 1 - (NH - 1)) // NH
                tq = t_lo + o_r
                vq = (tq <= t_hi) & (tq < T)
                tq64 = bos + tq.to(tl.int64)
                p_q = q_ptr + tq64[:, None] * sq + h * K + o_k[None, :]
                b_q = tl.load(p_q, mask=vq[:, None], other=0.0).to(tl.float32)
                qn = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 1) + eps)[:, None]).to(dt)
                # a token's decay counts in the chunk of its first step
                fq = vq & (tq * NH >= s0)
                dq = tl.load(d_ptr + tq64 * sd + h, mask=fq, other=0.0).to(tl.float32)
                gq = tl.where(fq, _gate(dq, a_log, dt_bias, lower_bound, HAS_LB), 0.0)
                gq = tl.cumsum(gq, 0)
                sq_last = tq * NH + (NH - 1)
                b_o = tl.dot(qn, tl.trans(Sb)) * tl.exp(gq)[:, None]
                M1 = tl.dot(qn, tl.trans(k1)) * tl.exp(gq[:, None] - g1[None, :])
                M1 = tl.where((t1[None, :] <= sq_last[:, None]) & m1[None, :], M1, 0.0)
                M2 = tl.dot(qn, tl.trans(k2)) * tl.exp(gq[:, None] - g2[None, :])
                M2 = tl.where((t2[None, :] <= sq_last[:, None]) & m2[None, :], M2, 0.0)
                M3 = tl.dot(qn, tl.trans(k3)) * tl.exp(gq[:, None] - g3[None, :])
                M3 = tl.where((t3[None, :] <= sq_last[:, None]) & m3[None, :], M3, 0.0)
                M4 = tl.dot(qn, tl.trans(k4)) * tl.exp(gq[:, None] - g4[None, :])
                M4 = tl.where((t4[None, :] <= sq_last[:, None]) & m4[None, :], M4, 0.0)
                b_oi = tl.dot(M4.to(dt), nb4, tl.dot(M3.to(dt), nb3, tl.dot(M2.to(dt), nb2, tl.dot(M1.to(dt), nb1))))
                b_o = b_o * scale + b_oi * scale
                p_o = o_ptr + tq64[:, None] * so + h * V + o_v[None, :]
                tl.store(p_o, b_o.to(o_ptr.dtype.element_ty), mask=vq[:, None])

            # state: S <- exp(g_last) S + sum_s k_s^T (v'_s exp(g_last - g_s))
            d1 = (n1 * tl.where(m1, tl.exp(g_last - g1), 0.0)[:, None]).to(dt)
            d2 = (n2 * tl.where(m2, tl.exp(g_last - g2), 0.0)[:, None]).to(dt)
            d3 = (n3 * tl.where(m3, tl.exp(g_last - g3), 0.0)[:, None]).to(dt)
            d4 = (n4 * tl.where(m4, tl.exp(g_last - g4), 0.0)[:, None]).to(dt)
            S = S * tl.exp(g_last)
            S += tl.dot(tl.trans(d4), k4, tl.dot(tl.trans(d3), k3, tl.dot(tl.trans(d2), k2, tl.dot(tl.trans(d1), k1))))
            if c == ck_c:
                tl.store(ckst_ptr + n * ck_row + h * ck_head + o_v[:, None] * K + o_k[None, :],
                         S.to(ckst_ptr.dtype.element_ty))
        tl.store(p_s, S.to(st_ptr.dtype.element_ty))


@triton.jit
def _inv_unit_lower4(A11, A22, A33, A44, m_I, SOLVE: tl.constexpr, PREC: tl.constexpr):
    """(I + A)^-1 of four strictly lower 16x16 blocks."""
    if SOLVE == 2:
        # FLA's forward substitution with the row of -A also read as a column
        # from A^T, so that no vector changes layout inside the loop
        o_i = tl.arange(0, 16)
        T11 = tl.trans(A11)
        T22 = tl.trans(A22)
        T33 = tl.trans(A33)
        T44 = tl.trans(A44)
        Ai11 = -A11
        Ai22 = -A22
        Ai33 = -A33
        Ai44 = -A44
        for i in range(2, 16):
            sel = (o_i == i)[:, None]
            selc = (o_i == i)[None, :]
            c1 = -tl.sum(tl.where(selc, T11, 0.0), 1)
            c2 = -tl.sum(tl.where(selc, T22, 0.0), 1)
            c3 = -tl.sum(tl.where(selc, T33, 0.0), 1)
            c4 = -tl.sum(tl.where(selc, T44, 0.0), 1)
            a1 = -tl.sum(tl.where(sel, A11, 0.0), 0) + tl.sum(c1[:, None] * Ai11, 0)
            a2 = -tl.sum(tl.where(sel, A22, 0.0), 0) + tl.sum(c2[:, None] * Ai22, 0)
            a3 = -tl.sum(tl.where(sel, A33, 0.0), 0) + tl.sum(c3[:, None] * Ai33, 0)
            a4 = -tl.sum(tl.where(sel, A44, 0.0), 0) + tl.sum(c4[:, None] * Ai44, 0)
            Ai11 = tl.where(sel, a1[None, :], Ai11)
            Ai22 = tl.where(sel, a2[None, :], Ai22)
            Ai33 = tl.where(sel, a3[None, :], Ai33)
            Ai44 = tl.where(sel, a4[None, :], Ai44)
        Ai11 += m_I
        Ai22 += m_I
        Ai33 += m_I
        Ai44 += m_I
    elif SOLVE == 0:
        # forward substitution, as FLA's solve_tril
        o_i = tl.arange(0, 16)
        Ai11 = -A11
        Ai22 = -A22
        Ai33 = -A33
        Ai44 = -A44
        for i in range(2, 16):
            sel = (o_i == i)[:, None]
            a1 = -tl.sum(tl.where(sel, A11, 0.0), 0)
            a2 = -tl.sum(tl.where(sel, A22, 0.0), 0)
            a3 = -tl.sum(tl.where(sel, A33, 0.0), 0)
            a4 = -tl.sum(tl.where(sel, A44, 0.0), 0)
            a1 += tl.sum(a1[:, None] * Ai11, 0)
            a2 += tl.sum(a2[:, None] * Ai22, 0)
            a3 += tl.sum(a3[:, None] * Ai33, 0)
            a4 += tl.sum(a4[:, None] * Ai44, 0)
            Ai11 = tl.where(sel, a1[None, :], Ai11)
            Ai22 = tl.where(sel, a2[None, :], Ai22)
            Ai33 = tl.where(sel, a3[None, :], Ai33)
            Ai44 = tl.where(sel, a4[None, :], Ai44)
        Ai11 += m_I
        Ai22 += m_I
        Ai33 += m_I
        Ai44 += m_I
    else:
        # nilpotent N (N^16 = 0): (I + N)^-1 = (I - N)(I + N^2)(I + N^4)(I + N^8)
        Ai11 = _inv_unit_lower(A11, m_I, PREC)
        Ai22 = _inv_unit_lower(A22, m_I, PREC)
        Ai33 = _inv_unit_lower(A33, m_I, PREC)
        Ai44 = _inv_unit_lower(A44, m_I, PREC)
    return Ai11, Ai22, Ai33, Ai44


@triton.jit
def _chunk_of(cg, cu_ptr, N, NH: tl.constexpr, BT: tl.constexpr):
    """Sequence, chunk and token offset/length of global chunk `cg` (the chunks
    of the sequences laid end to end); n = -1 past the last chunk."""
    base = 0
    n_sel = -1
    c_sel = 0
    bos_sel = 0
    T_sel = 0
    for n in range(0, N):
        bos = tl.load(cu_ptr + n)
        T = tl.load(cu_ptr + n + 1) - bos
        nc = tl.cdiv(T * NH, BT)
        hit = (cg >= base) & (cg < base + nc)
        n_sel = tl.where(hit, n, n_sel)
        c_sel = tl.where(hit, cg - base, c_sel)
        bos_sel = tl.where(hit, bos, bos_sel)
        T_sel = tl.where(hit, T, T_sel)
        base += nc
    return n_sel, c_sel, bos_sel, T_sel


@triton.jit
def _gdp_wy_prep_kernel(
    q_ptr, k_ptr, d_ptr, b_ptr, a_log_ptr, dt_bias_ptr, t_ptr, m_ptr, cu_ptr, N,
    sq, sk, sd, sb, lower_bound, eps,
    v_ptr, qw_ptr, kw_ptr, vw_ptr, qs_ptr, ks_ptr, vs_ptr, sw, s_row, s_dim, s_tok, sidx_ptr, has_ptr,
    pq_ptr, pk_ptr, pv_ptr, sp,
    H: tl.constexpr, K: tl.constexpr, NH: tl.constexpr, BT: tl.constexpr,
    HAS_LB: tl.constexpr, PREC: tl.constexpr, SOLVE: tl.constexpr,
    V: tl.constexpr = 64, CONV: tl.constexpr = False,
):
    """Phase 1 (all chunks in parallel): T = (I + A)^-1 (bf16, lower 16x16
    blocks) and the masked, decayed q k^T of the chunk's real tokens (bf16)."""
    cg = tl.program_id(0)
    h = tl.program_id(1)
    n, c, bos32, T = _chunk_of(cg, cu_ptr, N, NH, BT)
    if CONV:
        # q_ptr / k_ptr / v_ptr = raw projections; the conv output goes to pq / pk / pv (row stride sp)
        crow = tl.load(sidx_ptr + tl.maximum(n, 0)).to(tl.int64)
        chas = tl.load(has_ptr + tl.maximum(n, 0)).to(tl.int32)
        cqs = qs_ptr + crow * s_row
        cks = ks_ptr + crow * s_row
        cvs = vs_ptr + crow * s_row
    else:
        crow = 0
        chas = 0
        cqs = qs_ptr
        cks = ks_ptr
        cvs = vs_ptr
    if (n >= 0) & (crow >= 0):
        bos = bos32.to(tl.int64)
        a_log = tl.load(a_log_ptr + h).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + h).to(tl.float32)
        s0 = c * BT
        o_i = tl.arange(0, 16)
        o_r = tl.arange(0, 32)
        o_k = tl.arange(0, K)
        m_I = o_i[:, None] == o_i[None, :]
        k1, _1, b1, g1, m1, t1 = _load_steps(
            k_ptr, k_ptr, b_ptr, d_ptr, bos, T, s0, sk, 0, sb, sd, h, 0,
            a_log, dt_bias, lower_bound, eps, NH, K, 16, 16, HAS_LB, 16, False,
            kw_ptr, cks, sw, s_dim, s_tok, chas, pk_ptr, sp, CONV)
        k2, _2, b2, g2, m2, t2 = _load_steps(
            k_ptr, k_ptr, b_ptr, d_ptr, bos, T, s0 + 16, sk, 0, sb, sd, h, 0,
            a_log, dt_bias, lower_bound, eps, NH, K, 16, 16, HAS_LB, 16, False,
            kw_ptr, cks, sw, s_dim, s_tok, chas, pk_ptr, sp, CONV)
        k3, _3, b3, g3, m3, t3 = _load_steps(
            k_ptr, k_ptr, b_ptr, d_ptr, bos, T, s0 + 32, sk, 0, sb, sd, h, 0,
            a_log, dt_bias, lower_bound, eps, NH, K, 16, 16, HAS_LB, 16, False,
            kw_ptr, cks, sw, s_dim, s_tok, chas, pk_ptr, sp, CONV)
        k4, _4, b4, g4, m4, t4 = _load_steps(
            k_ptr, k_ptr, b_ptr, d_ptr, bos, T, s0 + 48, sk, 0, sb, sd, h, 0,
            a_log, dt_bias, lower_bound, eps, NH, K, 16, 16, HAS_LB, 16, False,
            kw_ptr, cks, sw, s_dim, s_tok, chas, pk_ptr, sp, CONV)
        if CONV:
            # v of the chunk's steps: conv + store only (the recurrent kernel reads it)
            o_s = tl.arange(0, BT)
            s_v = s0 + o_s
            tok_v = s_v // NH
            ok_v = tok_v < T
            rel_v = (h * NH * V) + (s_v % NH)[:, None] * V + tl.arange(0, V)[None, :]
            vc = _conv_tile(v_ptr, sk, vw_ptr, sw, cvs, s_dim, s_tok, chas, bos, tok_v, ok_v, rel_v, BT, V)
            tl.store(pv_ptr + (bos + tok_v.to(tl.int64))[:, None] * sp + rel_v, vc, mask=ok_v[:, None])
        g1, g2, g3, g4, g_last = _chunk_cumsum(
            d_ptr, bos, T, s0, sd, h, a_log, dt_bias, lower_bound, NH, BT, HAS_LB)
        A11 = _gram(k1, k1, g1, g1, b1, True)
        A22 = _gram(k2, k2, g2, g2, b2, True)
        A33 = _gram(k3, k3, g3, g3, b3, True)
        A44 = _gram(k4, k4, g4, g4, b4, True)
        A21 = _gram(k2, k1, g2, g1, b2, False)
        A31 = _gram(k3, k1, g3, g1, b3, False)
        A32 = _gram(k3, k2, g3, g2, b3, False)
        A41 = _gram(k4, k1, g4, g1, b4, False)
        A42 = _gram(k4, k2, g4, g2, b4, False)
        A43 = _gram(k4, k3, g4, g3, b4, False)
        Ai11, Ai22, Ai33, Ai44 = _inv_unit_lower4(A11, A22, A33, A44, m_I, SOLVE, PREC)
        Ai21 = -tl.dot(tl.dot(Ai22, A21, input_precision=PREC), Ai11, input_precision=PREC)
        Ai32 = -tl.dot(tl.dot(Ai33, A32, input_precision=PREC), Ai22, input_precision=PREC)
        Ai43 = -tl.dot(tl.dot(Ai44, A43, input_precision=PREC), Ai33, input_precision=PREC)
        Ai31 = -tl.dot(
            Ai33,
            tl.dot(A31, Ai11, input_precision=PREC) + tl.dot(A32, Ai21, input_precision=PREC),
            input_precision=PREC,
        )
        Ai42 = -tl.dot(
            Ai44,
            tl.dot(A42, Ai22, input_precision=PREC) + tl.dot(A43, Ai32, input_precision=PREC),
            input_precision=PREC,
        )
        Ai41 = -tl.dot(
            Ai44,
            tl.dot(A41, Ai11, input_precision=PREC)
            + tl.dot(A42, Ai21, input_precision=PREC)
            + tl.dot(A43, Ai31, input_precision=PREC),
            input_precision=PREC,
        )
        dt = k1.dtype
        tb = t_ptr + (cg.to(tl.int64) * H + h) * (BT * BT)
        pr = o_i[:, None] * BT + o_i[None, :]
        tl.store(tb + pr, Ai11.to(dt))
        tl.store(tb + pr + 16 * BT, Ai21.to(dt))
        tl.store(tb + pr + 16 * BT + 16, Ai22.to(dt))
        tl.store(tb + pr + 32 * BT, Ai31.to(dt))
        tl.store(tb + pr + 32 * BT + 16, Ai32.to(dt))
        tl.store(tb + pr + 32 * BT + 32, Ai33.to(dt))
        tl.store(tb + pr + 48 * BT, Ai41.to(dt))
        tl.store(tb + pr + 48 * BT + 16, Ai42.to(dt))
        tl.store(tb + pr + 48 * BT + 32, Ai43.to(dt))
        tl.store(tb + pr + 48 * BT + 48, Ai44.to(dt))
        # q k^T of the tokens whose last step falls in the chunk
        t_lo = s0 // NH
        t_hi = (s0 + BT - 1 - (NH - 1)) // NH
        tq = t_lo + o_r
        vq = (tq <= t_hi) & (tq < T)
        tq64 = bos + tq.to(tl.int64)
        if CONV:
            # each token's q is owned by the chunk of its last step (vq): conv, store, use
            rel_q = h * K + o_r[:, None] * 0 + o_k[None, :]
            qc = _conv_tile(q_ptr, sq, qw_ptr, sw, cqs, s_dim, s_tok, chas, bos, tq, vq, rel_q, 32, K)
            tl.store(pq_ptr + tq64[:, None] * sp + rel_q, qc, mask=vq[:, None])
            b_q = qc.to(tl.float32)
        else:
            b_q = tl.load(q_ptr + tq64[:, None] * sq + h * K + o_k[None, :], mask=vq[:, None], other=0.0).to(tl.float32)
        qn = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 1) + eps)[:, None]).to(dt)
        fq = vq & (tq * NH >= s0)
        dq = tl.load(d_ptr + tq64 * sd + h, mask=fq, other=0.0).to(tl.float32)
        gq = tl.cumsum(tl.where(fq, _gate(dq, a_log, dt_bias, lower_bound, HAS_LB), 0.0), 0)
        sq_last = tq * NH + (NH - 1)
        mb = m_ptr + (cg.to(tl.int64) * H + h) * (32 * BT) + o_r[:, None] * BT + o_i[None, :]
        M1 = tl.dot(qn, tl.trans(k1)) * tl.exp(gq[:, None] - g1[None, :])
        tl.store(mb, tl.where((t1[None, :] <= sq_last[:, None]) & m1[None, :], M1, 0.0).to(dt))
        M2 = tl.dot(qn, tl.trans(k2)) * tl.exp(gq[:, None] - g2[None, :])
        tl.store(mb + 16, tl.where((t2[None, :] <= sq_last[:, None]) & m2[None, :], M2, 0.0).to(dt))
        M3 = tl.dot(qn, tl.trans(k3)) * tl.exp(gq[:, None] - g3[None, :])
        tl.store(mb + 32, tl.where((t3[None, :] <= sq_last[:, None]) & m3[None, :], M3, 0.0).to(dt))
        M4 = tl.dot(qn, tl.trans(k4)) * tl.exp(gq[:, None] - g4[None, :])
        tl.store(mb + 48, tl.where((t4[None, :] <= sq_last[:, None]) & m4[None, :], M4, 0.0).to(dt))


@triton.jit
def _gdp_wy_recur_kernel(
    q_ptr, k_ptr, v_ptr, d_ptr, b_ptr, a_log_ptr, dt_bias_ptr, o_ptr, t_ptr, m_ptr,
    st_ptr, sidx_ptr, has_ptr, cu_ptr,
    sq, sk, sv, sd, sb, so, st_row, st_head,
    lower_bound, scale, eps,
    ck_ptr, ckst_ptr, ck_row, ck_head,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NH: tl.constexpr,
    BT: tl.constexpr, BV: tl.constexpr, HAS_LB: tl.constexpr,
):
    """Phase 2 (each sequence's chunks in order): w = T k~, u = T v~, the new
    values, the outputs and the state, with 64-step tiles."""
    iv = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.program_id(2)
    cg0 = 0
    for m in range(0, n):
        cg0 += tl.cdiv((tl.load(cu_ptr + m + 1) - tl.load(cu_ptr + m)) * NH, BT)
    bos = tl.load(cu_ptr + n).to(tl.int64)
    eos = tl.load(cu_ptr + n + 1).to(tl.int64)
    T = (eos - bos).to(tl.int32)
    row = tl.load(sidx_ptr + n).to(tl.int64)
    if row >= 0:
        has = tl.load(has_ptr + n)
        a_log = tl.load(a_log_ptr + h).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + h).to(tl.float32)
        o_k = tl.arange(0, K)
        o_v = iv * BV + tl.arange(0, BV)
        o_t = tl.arange(0, BT)
        o_r = tl.arange(0, 32)
        p_s = st_ptr + row * st_row + h * st_head + o_v[:, None] * K + o_k[None, :]
        S = tl.load(p_s).to(tl.float32)
        S = tl.where(has != 0, S, 0.0)
        m_T = (o_t[:, None] // 16) >= (o_t[None, :] // 16)
        NT = tl.cdiv(T * NH, BT)
        ck_c = tl.load(ck_ptr + n)  # runtime (-1: none), so checkpoints add no specialization
        for c in range(0, NT):
            s0 = c * BT
            cg = (cg0 + c).to(tl.int64)
            kn, b_v, beta, g, valid, st = _load_steps(
                k_ptr, v_ptr, b_ptr, d_ptr, bos, T, s0, sk, sv, sb, sd, h, iv,
                a_log, dt_bias, lower_bound, eps, NH, K, V, BV, HAS_LB, BT, True)
            g = tl.cumsum(g, 0)
            g_last = tl.sum(tl.where(o_t == BT - 1, g, 0.0), 0)
            dt = kn.dtype
            Tm = tl.load(t_ptr + (cg * H + h) * (BT * BT) + o_t[:, None] * BT + o_t[None, :], mask=m_T, other=0.0)
            kb = (kn * beta[:, None] * tl.exp(g)[:, None]).to(dt)
            vb = (b_v * beta[:, None]).to(dt)
            w = tl.dot(Tm, kb).to(dt)
            u = tl.dot(Tm, vb).to(dt)
            Sb = S.to(dt)
            vn = u.to(tl.float32) - tl.dot(w, tl.trans(Sb))
            vnb = vn.to(dt)
            t_lo = s0 // NH
            t_hi = (s0 + BT - 1 - (NH - 1)) // NH
            tq = t_lo + o_r
            vq = (tq <= t_hi) & (tq < T)
            tq64 = bos + tq.to(tl.int64)
            b_q = tl.load(q_ptr + tq64[:, None] * sq + h * K + o_k[None, :], mask=vq[:, None], other=0.0).to(tl.float32)
            qn = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 1) + eps)[:, None]).to(dt)
            fq = vq & (tq * NH >= s0)
            dq = tl.load(d_ptr + tq64 * sd + h, mask=fq, other=0.0).to(tl.float32)
            gq = tl.cumsum(tl.where(fq, _gate(dq, a_log, dt_bias, lower_bound, HAS_LB), 0.0), 0)
            Mq = tl.load(m_ptr + (cg * H + h) * (32 * BT) + o_r[:, None] * BT + o_t[None, :])
            b_o = tl.dot(qn, tl.trans(Sb)) * tl.exp(gq)[:, None]
            b_o = b_o * scale + tl.dot(Mq, vnb) * scale
            tl.store(o_ptr + tq64[:, None] * so + h * V + o_v[None, :], b_o.to(o_ptr.dtype.element_ty), mask=vq[:, None])
            vd = (vn * tl.where(valid, tl.exp(g_last - g), 0.0)[:, None]).to(dt)
            S = S * tl.exp(g_last)
            # k^T v' rounded before the add, as FLA's `b_h += tl.trans(tl.dot(b_k, b_v))`
            # (a plain `S += tl.dot(...)` becomes the dot's accumulator)
            S += tl.trans(tl.dot(tl.trans(kn), vd))
            if c == ck_c:
                tl.store(ckst_ptr + n * ck_row + h * ck_head + o_v[:, None] * K + o_k[None, :],
                         S.to(ckst_ptr.dtype.element_ty))
        tl.store(p_s, S.to(st_ptr.dtype.element_ty))


@triton.jit
def _tap(x_ptr, sx, s_ptr, s_dim, s_tok, has, bos, src, valid, rel):
    """one tap row set of _conv_tile: raw rows `src` (in-sequence), or the conv-state slots for src < 0 (has)"""
    in_x = valid & (src >= 0)
    xv = tl.load(x_ptr + (bos + src.to(tl.int64))[:, None] * sx + rel, mask=in_x[:, None], other=0.0)
    in_s = valid & (src < 0) & (has != 0)
    sv = tl.load(s_ptr + rel * s_dim + (3 + src)[:, None] * s_tok, mask=in_s[:, None], other=0.0)
    return tl.where(in_s[:, None], sv, xv)


@triton.jit
def _conv_math(x0, x1, x2, x3, w_ptr, sw, rel, R: tl.constexpr, C: tl.constexpr):
    """_conv_tile's arithmetic on prefetched taps (fp32 products accumulated in tap order from zero, silu, bf16)"""
    acc = tl.zeros([R, C], dtype=tl.float32)
    acc += x0.to(tl.float32) * tl.load(w_ptr + rel * sw + 0).to(tl.float32)
    acc += x1.to(tl.float32) * tl.load(w_ptr + rel * sw + 1).to(tl.float32)
    acc += x2.to(tl.float32) * tl.load(w_ptr + rel * sw + 2).to(tl.float32)
    acc += x3.to(tl.float32) * tl.load(w_ptr + rel * sw + 3).to(tl.float32)
    acc = acc / (1 + tl.exp(-acc))
    return acc.to(x0.dtype)


@triton.jit
def _recur_loads(
    q_ptr, k_ptr, v_ptr, d_ptr, b_ptr, t_ptr, m_ptr, bos, T, c, NT, cg0,
    sq, sk, sv, sd, sb, h, iv,
    xq_ptr, xv_ptr, cq_ptr, cv_ptr, sx, cs_dim, cs_tok, has,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NH: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
    VCONV: tl.constexpr, QCONV: tl.constexpr, PF_TM: tl.constexpr = True, PF_MQ: tl.constexpr = True,
):
    """round 10: the raw loads of chunk c of _gdp_wy_recur_kernel (masked off for c >= NT);
    VCONV / QCONV: the 4 conv taps of v / q instead of the post-conv rows."""
    live = c < NT
    s0 = c * BT
    o_t = tl.arange(0, BT)
    o_r = tl.arange(0, 32)
    o_k = tl.arange(0, K)
    s = s0 + o_t
    tok = s // NH
    j = s % NH
    valid = (tok < T) & live
    t64 = bos + tok.to(tl.int64)
    b_k = tl.load(k_ptr + t64[:, None] * sk + (h * NH * K) + j[:, None] * K + o_k[None, :], mask=valid[:, None],
                  other=0.0)
    o_v = iv * BV + tl.arange(0, BV)
    if VCONV:
        rv = (h * NH * V) + j[:, None] * V + o_v[None, :]
        v0 = _tap(xv_ptr, sx, cv_ptr, cs_dim, cs_tok, has, bos, tok - 3, valid, rv)
        v1 = _tap(xv_ptr, sx, cv_ptr, cs_dim, cs_tok, has, bos, tok - 2, valid, rv)
        v2 = _tap(xv_ptr, sx, cv_ptr, cs_dim, cs_tok, has, bos, tok - 1, valid, rv)
        v3 = _tap(xv_ptr, sx, cv_ptr, cs_dim, cs_tok, has, bos, tok, valid, rv)
    else:
        v0 = tl.load(v_ptr + t64[:, None] * sv + (h * NH * V) + j[:, None] * V + o_v[None, :], mask=valid[:, None],
                     other=0.0)
        v1 = v0
        v2 = v0
        v3 = v0
    bl = tl.load(b_ptr + t64 * sb + h * NH + j, mask=valid, other=0.0)
    first = valid & (j == 0)
    d = tl.load(d_ptr + t64 * sd + h, mask=first, other=0.0)
    cg = (cg0 + c).to(tl.int64)
    m_T = (o_t[:, None] // 16) >= (o_t[None, :] // 16)
    if PF_TM:
        Tm = tl.load(t_ptr + (cg * H + h) * (BT * BT) + o_t[:, None] * BT + o_t[None, :], mask=m_T & live, other=0.0)
    else:
        Tm = tl.zeros([1, 1], dtype=tl.float32)
    t_lo = s0 // NH
    t_hi = (s0 + BT - 1 - (NH - 1)) // NH
    tq = t_lo + o_r
    vq = (tq <= t_hi) & (tq < T) & live
    tq64 = bos + tq.to(tl.int64)
    if QCONV:
        rq = h * K + tl.zeros([32, K], dtype=tl.int32) + o_k[None, :]
        q0 = _tap(xq_ptr, sx, cq_ptr, cs_dim, cs_tok, has, bos, tq - 3, vq, rq)
        q1 = _tap(xq_ptr, sx, cq_ptr, cs_dim, cs_tok, has, bos, tq - 2, vq, rq)
        q2 = _tap(xq_ptr, sx, cq_ptr, cs_dim, cs_tok, has, bos, tq - 1, vq, rq)
        q3 = _tap(xq_ptr, sx, cq_ptr, cs_dim, cs_tok, has, bos, tq, vq, rq)
    else:
        q0 = tl.load(q_ptr + tq64[:, None] * sq + h * K + o_k[None, :], mask=vq[:, None], other=0.0)
        q1 = q0
        q2 = q0
        q3 = q0
    fq = vq & (tq * NH >= s0)
    dq = tl.load(d_ptr + tq64 * sd + h, mask=fq, other=0.0)
    if PF_MQ:
        Mq = tl.load(m_ptr + (cg * H + h) * (32 * BT) + o_r[:, None] * BT + o_t[None, :], mask=live, other=0.0)
    else:
        Mq = tl.zeros([1, 1], dtype=tl.float32)
    return b_k, v0, v1, v2, v3, bl, d, Tm, q0, q1, q2, q3, dq, Mq


@triton.jit
def _gdp_wy_recur_pf_kernel(
    q_ptr, k_ptr, v_ptr, d_ptr, b_ptr, a_log_ptr, dt_bias_ptr, o_ptr, t_ptr, m_ptr,
    st_ptr, sidx_ptr, has_ptr, cu_ptr,
    sq, sk, sv, sd, sb, so, st_row, st_head,
    lower_bound, scale, eps,
    ck_ptr, ckst_ptr, ck_row, ck_head,
    xq_ptr, xv_ptr, wq_ptr, wv_ptr, cq_ptr, cv_ptr, sx, sw, cs_row, cs_dim, cs_tok,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NH: tl.constexpr,
    BT: tl.constexpr, BV: tl.constexpr, HAS_LB: tl.constexpr,
    VCONV: tl.constexpr = False, QCONV: tl.constexpr = False, PF_TM: tl.constexpr = True,
    PF_MQ: tl.constexpr = True,
):
    """_gdp_wy_recur_kernel with chunk c + 1's loads issued before chunk c's math (same arithmetic)."""
    iv = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.program_id(2)
    cg0 = 0
    for m in range(0, n):
        cg0 += tl.cdiv((tl.load(cu_ptr + m + 1) - tl.load(cu_ptr + m)) * NH, BT)
    bos = tl.load(cu_ptr + n).to(tl.int64)
    eos = tl.load(cu_ptr + n + 1).to(tl.int64)
    T = (eos - bos).to(tl.int32)
    row = tl.load(sidx_ptr + n).to(tl.int64)
    if row >= 0:
        has = tl.load(has_ptr + n)
        a_log = tl.load(a_log_ptr + h).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + h).to(tl.float32)
        o_k = tl.arange(0, K)
        o_v = iv * BV + tl.arange(0, BV)
        o_t = tl.arange(0, BT)
        o_r = tl.arange(0, 32)
        p_s = st_ptr + row * st_row + h * st_head + o_v[:, None] * K + o_k[None, :]
        S = tl.load(p_s).to(tl.float32)
        S = tl.where(has != 0, S, 0.0)
        NT = tl.cdiv(T * NH, BT)
        ck_c = tl.load(ck_ptr + n)
        cqr = cq_ptr + row * cs_row
        cvr = cv_ptr + row * cs_row
        rq = h * K + tl.zeros([32, K], dtype=tl.int32) + o_k[None, :]
        nb_k, nv0, nv1, nv2, nv3, nbl, nd, nTm, nq0, nq1, nq2, nq3, ndq, nMq = _recur_loads(
            q_ptr, k_ptr, v_ptr, d_ptr, b_ptr, t_ptr, m_ptr, bos, T, 0, NT, cg0, sq, sk, sv, sd, sb, h, iv,
            xq_ptr, xv_ptr, cqr, cvr, sx, cs_dim, cs_tok, has, H, K, V, NH, BT, BV, VCONV, QCONV, PF_TM, PF_MQ)
        m_T = (o_t[:, None] // 16) >= (o_t[None, :] // 16)
        for c in range(0, NT):
            b_kr, v0, v1, v2, v3, blr, dr, Tm, q0, q1, q2, q3, dqr, Mq = (
                nb_k, nv0, nv1, nv2, nv3, nbl, nd, nTm, nq0, nq1, nq2, nq3, ndq, nMq)
            nb_k, nv0, nv1, nv2, nv3, nbl, nd, nTm, nq0, nq1, nq2, nq3, ndq, nMq = _recur_loads(
                q_ptr, k_ptr, v_ptr, d_ptr, b_ptr, t_ptr, m_ptr, bos, T, c + 1, NT, cg0, sq, sk, sv, sd, sb, h,
                iv, xq_ptr, xv_ptr, cqr, cvr, sx, cs_dim, cs_tok, has, H, K, V, NH, BT, BV, VCONV, QCONV, PF_TM, PF_MQ)
            s0 = c * BT
            cgc = (cg0 + c).to(tl.int64)
            if not PF_TM:
                Tm = tl.load(t_ptr + (cgc * H + h) * (BT * BT) + o_t[:, None] * BT + o_t[None, :], mask=m_T, other=0.0)
            if not PF_MQ:
                Mq = tl.load(m_ptr + (cgc * H + h) * (32 * BT) + o_r[:, None] * BT + o_t[None, :])
            # = _load_steps(..., ROWS=BT, LOAD_V=True)
            st = s0 + o_t
            tok = st // NH
            j = st % NH
            valid = tok < T
            b_k = b_kr.to(tl.float32)
            rs = tl.rsqrt(tl.sum(b_k * b_k, 1) + eps)
            kn = (b_k * rs[:, None]).to(k_ptr.dtype.element_ty)
            if VCONV:
                b_v = _conv_math(v0, v1, v2, v3, wv_ptr, sw, (h * NH * V) + j[:, None] * V + o_v[None, :], BT, BV)
            else:
                b_v = v0
            bl = blr.to(tl.float32)
            beta = tl.where(valid, tl.math.div_rn(1.0, 1.0 + tldevice.exp(-bl)), 0.0)
            first = valid & (j == 0)
            d = dr.to(tl.float32)
            g = tl.where(first, _gate(d, a_log, dt_bias, lower_bound, HAS_LB), 0.0)
            # = the body of _gdp_wy_recur_kernel
            g = tl.cumsum(g, 0)
            g_last = tl.sum(tl.where(o_t == BT - 1, g, 0.0), 0)
            dt = kn.dtype
            kb = (kn * beta[:, None] * tl.exp(g)[:, None]).to(dt)
            vb = (b_v * beta[:, None]).to(dt)
            w = tl.dot(Tm, kb).to(dt)
            u = tl.dot(Tm, vb).to(dt)
            Sb = S.to(dt)
            vn = u.to(tl.float32) - tl.dot(w, tl.trans(Sb))
            vnb = vn.to(dt)
            t_lo = s0 // NH
            t_hi = (s0 + BT - 1 - (NH - 1)) // NH
            tq = t_lo + o_r
            vq = (tq <= t_hi) & (tq < T)
            tq64 = bos + tq.to(tl.int64)
            if QCONV:
                b_q = _conv_math(q0, q1, q2, q3, wq_ptr, sw, rq, 32, K).to(tl.float32)
            else:
                b_q = q0.to(tl.float32)
            qn = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 1) + eps)[:, None]).to(dt)
            fq = vq & (tq * NH >= s0)
            dq = dqr.to(tl.float32)
            gq = tl.cumsum(tl.where(fq, _gate(dq, a_log, dt_bias, lower_bound, HAS_LB), 0.0), 0)
            b_o = tl.dot(qn, tl.trans(Sb)) * tl.exp(gq)[:, None]
            b_o = b_o * scale + tl.dot(Mq, vnb) * scale
            tl.store(o_ptr + tq64[:, None] * so + h * V + o_v[None, :], b_o.to(o_ptr.dtype.element_ty), mask=vq[:, None])
            vd = (vn * tl.where(valid, tl.exp(g_last - g), 0.0)[:, None]).to(dt)
            S = S * tl.exp(g_last)
            S += tl.trans(tl.dot(tl.trans(kn), vd))
            if c == ck_c:
                tl.store(ckst_ptr + n * ck_row + h * ck_head + o_v[:, None] * K + o_k[None, :],
                         S.to(ckst_ptr.dtype.element_ty))
        tl.store(p_s, S.to(st_ptr.dtype.element_ty))

def supported(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ssm_state: torch.Tensor,
    out: torch.Tensor | None = None,
) -> bool:
    T, H, K = q.shape
    if out is not None and not (out.dim() == 3 and out.stride(2) == 1 and out.stride(1) == 64):
        return False
    return (
        k.dim() == 4 and v.dim() == 4
        and k.shape[2] == 3 and K == 128 and v.shape[-1] == 64 and v.shape[1] == H
        and q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype and v.dtype == q.dtype
        and q.stride(2) == 1 and q.stride(1) == K
        and k.stride(3) == 1 and k.stride(2) == K and k.stride(1) == 3 * K
        and v.stride(3) == 1 and v.stride(2) == 64 and v.stride(1) == 3 * 64
        and ssm_state.dim() == 4 and ssm_state.stride(3) == 1 and ssm_state.stride(2) == K
        and ssm_state.shape[1] == H and ssm_state.shape[2] == 64 and ssm_state.shape[3] == K
    )


_CAPTURE = os.environ.get("VLLM_ML5_GDP_WY_CAPTURE", "")  # dir; layer suffixes in _CAPTURE_LAYERS
_CAPTURE_LAYERS = os.environ.get("VLLM_ML5_GDP_WY_CAPTURE_LAYERS", "layers.1.,layers.35.,layers.38.").split(",")
_CAPTURED: set = set()


def shadow_capture(prefix, q, k, v, decay, beta_logits, a_log, dt_bias, init, has, cu, out, fs) -> None:
    if not _CAPTURE or q.shape[0] < 4000:
        return
    key = next((x for x in _CAPTURE_LAYERS if x and x in prefix + "."), None)
    if key is None or key in _CAPTURED:
        return
    _CAPTURED.add(key)
    d = {n: t.detach().contiguous().cpu() for n, t in dict(
        q=q, k=k, v=v, decay=decay, beta_logits=beta_logits, a_log=a_log, dt_bias=dt_bias,
        init=init, has=has, cu=cu, out=out, fs=fs).items()}
    torch.save(d, os.path.join(_CAPTURE, f"cap_{key.strip('.').replace('.', '_')}.pt"))
    print(f"[gdp_wy shadow] captured {prefix} T={q.shape[0]}", flush=True)


def shadow_report(prefix, ref_out, out, ref_state, state, cu_seqlens) -> None:
    if _SHADOW_LEFT[0] <= 0 or ref_out.shape[0] < 512:
        return
    _SHADOW_LEFT[0] -= 1
    a, b = out.float(), ref_out.float()
    rel = ((a - b).norm() / (b.norm() + 1e-30)).item()
    neq = (out.view(torch.int16) != ref_out.view(torch.int16)).float().mean().item() * 100
    sa, sb = state.float(), ref_state.float()
    srel = ((sa - sb).norm() / (sb.norm() + 1e-30)).item()
    print(f"[gdp_wy shadow] {prefix} T={ref_out.shape[0]} N={cu_seqlens.numel() - 1} out rel {rel:.3e} "
          f"bf16 differ {neq:.3f}% max {(a - b).abs().max().item():.3e} | state rel {srel:.3e} "
          f"| nan {torch.isnan(out).any().item()}", flush=True)


_NO_CK: dict = {}


def _no_checkpoints(n: int, device) -> torch.Tensor:
    """A device buffer of >= n int32 -1 (no checkpoint chunk), kept per device."""
    buf = _NO_CK.get(device)
    if buf is None or buf.numel() < n:
        buf = torch.full((max(n, 1024),), -1, dtype=torch.int32, device=device)
        _NO_CK[device] = buf
    return buf


@torch.compiler.disable
def gdp_wy_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    bv: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    solve: int | None = None,
    skip: int = 0,
    prec: str | None = None,
    split: int | None = None,
    prep_warps: int | None = None,
    recur_warps: int | None = None,
    bv_r: int | None = None,
    ckpt_chunks: torch.Tensor | None = None,
    ckpt_states: torch.Tensor | None = None,
    ckpt_row0: int = 0,
    conv: tuple | None = None,
) -> torch.Tensor:
    """Gated DeltaProduct prefill in the state pool.

    q [T, H, 128], k [T, H, 3, 128], v [T, H, 3, 64] (strided token rows),
    decay [T, H] decay logits, beta_logits [T, H, 3], ssm_state [rows, H, 64, 128],
    state_indices / has_initial_state [N], cu_seqlens [N + 1] int32,
    out [T, H, 64] (written).
    ckpt_chunks [N] int32 (optional): the chunk after which sequence n's state is also written to
    ckpt_states[ckpt_row0 + n] ([rows, H, 64, 128]), -1 for none.
    conv (optional, round 7): (filter [dim, 4], conv_state [rows, dim, >= 3]); q / k / v are then the raw (pre-conv)
    q / k / v sections of one [T, dim] projection, convolved by the prep kernel (split variant forced); the conv
    states are not updated here (conv_state_update, after this call)."""
    T, H, K = q.shape
    NH = k.shape[2]
    V = v.shape[-1]
    N = cu_seqlens.numel() - 1
    bv = bv or _BV
    assert decay.stride(-1) == 1 and beta_logits.stride(-1) == 1 and beta_logits.stride(-2) == NH
    assert out.stride(-1) == 1 and out.stride(-2) == V
    assert state_indices.is_contiguous()
    if N <= 0 or T == 0:
        return out
    if ckpt_chunks is not None:
        assert ckpt_states is not None and ckpt_states.stride(3) == 1 and ckpt_states.stride(2) == K
        # row 0 folded into the pointer: a varying int argument would be specialized (0 / 1 / other)
        ck_args = (ckpt_chunks, ckpt_states[ckpt_row0:], ckpt_states.stride(0), ckpt_states.stride(1))
    else:
        ck_args = (_no_checkpoints(N, q.device), ssm_state, ssm_state.stride(0), ssm_state.stride(1))
    has = has_initial_state
    if has.dtype == torch.bool:
        has = has.view(torch.uint8)
    if split is None:
        split = _SPLIT if _SPLIT >= 0 else int(N <= _SPLIT_MAX_SEQS)
    xq, xk, xv = q, k, v
    if conv is not None:
        cw, cs = conv
        qd, kd, vd = H * K, H * NH * K, H * NH * V
        es = q.element_size()
        assert cw.stride(1) == 1 and cw.shape[1] == 4 and cw.shape[0] == qd + kd + vd
        # One row has no meaningful row stride.
        assert T == 1 or q.stride(0) == k.stride(0) == v.stride(0)
        assert q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        assert k.data_ptr() == q.data_ptr() + qd * es and v.data_ptr() == k.data_ptr() + kd * es
        post = torch.empty((T, qd + kd + vd), device=q.device, dtype=q.dtype)
        q = post[:, :qd].view(T, H, K)
        k = post[:, qd:qd + kd].view(T, H, NH, K)
        v = post[:, qd + kd:].view(T, H, NH, V)
        conv_args = (xv, cw, cw[qd:], cw[qd + kd:], cs, cs[:, qd:], cs[:, qd + kd:],
                     cw.stride(0), cs.stride(0), cs.stride(1), cs.stride(2), state_indices, has,
                     q, k, v, post.stride(0))
        split = 1
        global _CONV_LOGGED
        if not _CONV_LOGGED:
            _CONV_LOGGED = True
            from vllm.logger import init_logger
            init_logger(__name__).info("VLLM_ML5_GDP_CONV_FUSE: causal conv1d fused into the WY prep kernel (T=%d)", T)
    else:
        conv_args = (q, q, q, q, q, q, q, 0, 0, 0, 0, state_indices, has, q, q, q, 0)
    if split:
        nc_max = triton.cdiv(T * NH, _BT) + N
        t_scr = torch.empty((nc_max, H, _BT, _BT), device=q.device, dtype=q.dtype)
        m_scr = torch.empty((nc_max, H, 32, _BT), device=q.device, dtype=q.dtype)
        if _DEBUG_FILL:
            t_scr.fill_(float("nan"))
            m_scr.fill_(float("nan"))
        cprep = conv is not None and CPREP and (solve is None or solve == 0)
        use_pf = _RECUR_PF and N <= _RECUR_PF_MAXN  # few programs: one per SM at N = 1, latency-bound
        rbv = bv_r or _RBV
        cuda_recur = (cprep and _CUDA_RECUR and rbv == 32 and K == 128 and V == 64 and NH == 3 and _BT == 64
                      and q.dtype == torch.bfloat16 and ssm_state.dtype == torch.float32
                      and ck_args[1].dtype == torch.float32 and state_indices.dtype == torch.int32
                      and cu_seqlens.dtype == torch.int32 and ck_args[0].dtype == torch.int32
                      and ssm_state.stride(3) == 1 and ssm_state.stride(2) == K)
        vconv = (cprep and use_pf and _VCONV) or cuda_recur
        qconv = (vconv and _QCONV) or (cuda_recur and _CR_QCONV)
        kconv = cuda_recur and _CR_KCONV
        if cprep:
            assert cw.stride(0) == 4 and xq.stride(0) % 8 == 0 and post.stride(0) % 8 == 0
            assert decay.dtype in (torch.bfloat16, torch.float32) and beta_logits.dtype in (torch.bfloat16, torch.float32)
            al = a_log if a_log.dtype == torch.float32 and a_log.is_contiguous() else a_log.float().contiguous()
            db = dt_bias if dt_bias.dtype == torch.float32 and dt_bias.is_contiguous() else dt_bias.float().contiguous()
            rc = _libwyp().wyp_launch(
                xq.data_ptr(), xk.data_ptr(), xv.data_ptr(), xq.stride(0),
                cw.data_ptr(), cw[qd:].data_ptr(), cw[qd + kd:].data_ptr(), cw.stride(0),
                cs.data_ptr(), cs[:, qd:].data_ptr(), cs[:, qd + kd:].data_ptr(), cs.stride(0), cs.stride(1), cs.stride(2),
                state_indices.data_ptr(), has.data_ptr(), cu_seqlens.data_ptr(), N,
                decay.data_ptr(), decay.stride(0), int(decay.dtype == torch.float32),
                beta_logits.data_ptr(), beta_logits.stride(0), int(beta_logits.dtype == torch.float32),
                al.data_ptr(), db.data_ptr(), float(lower_bound) if lower_bound is not None else 0.0,
                int(lower_bound is not None), 1e-6, None if qconv else q.data_ptr(), None if kconv else k.data_ptr(),
                None if vconv else v.data_ptr(), post.stride(0),
                t_scr.data_ptr(), m_scr.data_ptr(), H, nc_max, None, 0, 0, torch.cuda.current_stream(q.device).cuda_stream)
            if rc != 0:
                raise RuntimeError(f"wyp_launch failed: {rc}")
        else:
            _gdp_wy_prep_kernel[(nc_max, H)](
                xq, xk, decay, beta_logits, a_log, dt_bias, t_scr, m_scr, cu_seqlens, N,
                xq.stride(0), xk.stride(0), decay.stride(0), beta_logits.stride(0),
                float(lower_bound) if lower_bound is not None else 0.0, 1e-6,
                *conv_args,
                H=H, K=K, NH=NH, BT=_BT, HAS_LB=lower_bound is not None, PREC=prec or _PREC,
                SOLVE=_SOLVE if solve is None else solve, V=V, CONV=conv is not None,
                num_warps=prep_warps or _PREP_WARPS, num_stages=_PREP_STAGES,
            )
        if _DEBUG_KEEP is not None:
            _DEBUG_KEEP["t"], _DEBUG_KEEP["m"] = t_scr, m_scr
            if conv is not None:
                _DEBUG_KEEP["post"] = post
        if cuda_recur:
            rc = _libwyr().wyr_launch(
                q.data_ptr(), q.stride(0), k.data_ptr(), k.stride(0), xq.data_ptr(), xk.data_ptr(), xv.data_ptr(),
                xq.stride(0), cw.data_ptr(), cw[qd:].data_ptr(), cw[qd + kd:].data_ptr(), cw.stride(0),
                cs.data_ptr(), cs[:, qd:].data_ptr(), cs[:, qd + kd:].data_ptr(), cs.stride(0), cs.stride(1),
                cs.stride(2), decay.data_ptr(), decay.stride(0), int(decay.dtype == torch.float32),
                beta_logits.data_ptr(), beta_logits.stride(0), int(beta_logits.dtype == torch.float32),
                al.data_ptr(), db.data_ptr(), float(lower_bound) if lower_bound is not None else 0.0,
                int(lower_bound is not None), K ** -0.5, 1e-6, out.data_ptr(), out.stride(0),
                t_scr.data_ptr(), m_scr.data_ptr(), ssm_state.data_ptr(), ssm_state.stride(0), ssm_state.stride(1),
                state_indices.data_ptr(), has.data_ptr(), cu_seqlens.data_ptr(), N,
                ck_args[0].data_ptr(), ck_args[1].data_ptr(), ck_args[2], ck_args[3], H,
                int(kconv) | (2 if qconv else 0), None, 0, 0, torch.cuda.current_stream(q.device).cuda_stream)
            if rc != 0:
                raise RuntimeError(f"wyr_launch failed: {rc}")
            return out
        if use_pf:
            if vconv:
                cx_args = (xq, xv, cw, cw[qd + kd:], cs, cs[:, qd + kd:], xq.stride(0), cw.stride(0),
                           cs.stride(0), cs.stride(1), cs.stride(2))
            else:
                cx_args = (q, q, q, q, q, q, 0, 0, 0, 0, 0)
            _gdp_wy_recur_pf_kernel[(V // rbv, H, N)](
                q, k, v, decay, beta_logits, a_log, dt_bias, out, t_scr, m_scr,
                ssm_state, state_indices, has, cu_seqlens,
                q.stride(0), k.stride(0), v.stride(0), decay.stride(0), beta_logits.stride(0), out.stride(0),
                ssm_state.stride(0), ssm_state.stride(1),
                float(lower_bound) if lower_bound is not None else 0.0, K ** -0.5, 1e-6,
                *ck_args, *cx_args,
                H=H, K=K, V=V, NH=NH, BT=_BT, BV=rbv, HAS_LB=lower_bound is not None, VCONV=vconv, QCONV=qconv,
                PF_TM=_PF_TM, PF_MQ=_PF_MQ,
                num_warps=recur_warps or _RECUR_WARPS_PF, num_stages=_RECUR_STAGES_PF,
            )
            return out
        _gdp_wy_recur_kernel[(V // rbv, H, N)](
            q, k, v, decay, beta_logits, a_log, dt_bias, out, t_scr, m_scr,
            ssm_state, state_indices, has, cu_seqlens,
            q.stride(0), k.stride(0), v.stride(0), decay.stride(0), beta_logits.stride(0), out.stride(0),
            ssm_state.stride(0), ssm_state.stride(1),
            float(lower_bound) if lower_bound is not None else 0.0, K ** -0.5, 1e-6,
            *ck_args,
            H=H, K=K, V=V, NH=NH, BT=_BT, BV=rbv, HAS_LB=lower_bound is not None,
            num_warps=recur_warps or _RECUR_WARPS, num_stages=_RECUR_STAGES,
        )
        return out
    grid = (V // bv, H, N)
    _gdp_wy_fwd_kernel[grid](
        q, k, v, decay, beta_logits, a_log, dt_bias, out,
        ssm_state, state_indices, has, cu_seqlens,
        q.stride(0), k.stride(0), v.stride(0), decay.stride(0), beta_logits.stride(0), out.stride(0),
        ssm_state.stride(0), ssm_state.stride(1),
        float(lower_bound) if lower_bound is not None else 0.0, K ** -0.5, 1e-6,
        *ck_args,
        H=H, K=K, V=V, NH=NH, BT=_BT, BV=bv, HAS_LB=lower_bound is not None,
        SOLVE=_SOLVE if solve is None else solve,
        SKIP=skip,
        PREC=prec or _PREC,
        num_warps=num_warps or _WARPS, num_stages=num_stages or _STAGES,
    )
    return out
