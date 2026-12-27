// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Wide-residual pass of large prefill calls: the stream writes, one or two reads with RMSNorm and the quantization to the
// next GEMMs' input formats of wide_hq.py's Triton kernel, without the BF16 rounding between the steps. The pass waits
// for DRAM, so a CTA is one row in 4 warps and small enough to run next to the CTAs of tpf_gemm.cuh. A thread has 3
// runs of 8 columns.
#pragma once
#include "tpf_common.cuh"

namespace tpf {

constexpr int WH = 3072, WS = 3;            // row width, streams
constexpr int WNT = 128, WJ = WH / 8 / WNT; // threads, column runs of a thread

// The streams (S8) are one INT8 row (tpf_common.cuh) of WS * WH values in the first part of their BF16 row; behind it lies
// the premix, an INT8 row of WH values: the streams' share of the read after the next write.
constexpr int S8_ROW = WS * WH * 17 / 16;

struct WideRead {
  const __nv_bfloat16* weight;  // RMSNorm weight
  __nv_bfloat16* normed;        // [rows][ld]
  long long ld;
  uint8_t* q;                   // mode 2: e4m3 [rows][WH]; mode 3: e2m1 [rows][WH / 2]
  uint8_t* qs;                  // mode 2: E8M0 [rows][WH / 32]; mode 3: e4m3 [rows][WH / 16]
  float* ts;                    // mode 3: FP32 [rows]
  float eps;
  int mode, store_normed;
};

struct WideUpdate {
  const uint8_t* x;  // BF16 rows or (s8) INT8 rows, or null
  long long bytes;   // of a row
  int s8;
};

struct WideWrite {
  const float *wl, *rl;  // write / retention logits [WS]
  float forget;
};

struct WidePrm {
  const uint8_t* st;       // streams [rows][st_bytes]
  long long st_bytes;
  WideUpdate u0, u, ux;    // deferred update (WRITE 3), update, second update
  uint8_t* out;            // new streams [rows][2 * WS * WH]
  WideWrite w0, w;         // of the deferred and of this update
  const float* read_logit[2];
  WideRead r[2];
  const float *next_rl, *next_logit;  // S8O: retention and read logits of the next pass, for the premix, or null
  float next_forget;
  int rows;
};

__device__ __forceinline__ float sigmoid(float x) { return __fdiv_rn(1.f, 1.f + expf(-x)); }
__device__ __forceinline__ float read_factor(const float* logit, int s) {
  return __bfloat162float(__float2bfloat16(sigmoid(logit[s])));
}
__device__ __forceinline__ float write_factor(const WideWrite& w, int s) { return sigmoid(w.wl[s]) * 2.f; }
__device__ __forceinline__ float keep_factor(const float* rl, float forget, int s) {
  return __fmaf_rn(sigmoid(-rl[s]), -forget, 1.f);
}

// 8 normed BF16 values of a row -> MXFP8 / NVFP4; returns the group's M3 scale bits (mode 3)
__device__ __forceinline__ uint32_t wide_quant(const WideRead& p, const float (&y)[8], long long R, int col) {
  float am = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(y[e]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  if (p.mode == 2) {
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const uint32_t e8 = (__float_as_uint(fmaxf(am * (1.f / 448.f), 1e-30f)) + 0x7FFFFFu) >> 23;
    const float m = __uint_as_float((254u - e8) << 23);
    if (R < 0) return 0u;
    *reinterpret_cast<uint2*>(p.q + R * WH + col) =
        make_uint2(e4m3x2(y[0] * m, y[1] * m) | (e4m3x2(y[2] * m, y[3] * m) << 16),
                   e4m3x2(y[4] * m, y[5] * m) | (e4m3x2(y[6] * m, y[7] * m) << 16));
    if (col % 32 == 0) p.qs[R * (WH / 32) + col / 32] = static_cast<uint8_t>(e8);
    return 0u;
  }
  const uint32_t m3 = (__float_as_uint(fmaxf(am * (1.f / 6.f), 1e-30f)) + 0x000FFFFFu) & 0xFFF00000u;
  const float m = __frcp_rn(__uint_as_float(m3));
  if (R >= 0)
    *reinterpret_cast<uint32_t*>(p.q + R * (WH / 2) + col / 2) =
        e2m1x2(y[0] * m, y[1] * m) | (e2m1x2(y[2] * m, y[3] * m) << 8) | (e2m1x2(y[4] * m, y[5] * m) << 16) |
        (e2m1x2(y[6] * m, y[7] * m) << 24);
  return m3;
}

// 8 values of an INT8 row of n values
struct S8Run {
  uint2 q;
  float c;
};
__device__ __forceinline__ S8Run load_s8(const uint8_t* row, int n, int col) {
  return {*reinterpret_cast<const uint2*>(row + col),
          __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(row + n)[col / 32])};
}
__device__ __forceinline__ void unpack_s8(float (&x)[8], const S8Run& v) {
  unpack4_s8(x, v.q.x);
  unpack4_s8(x + 4, v.q.y);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = __fmul_rn(x[e], v.c);
}
// 8 values of an update row; INT8: the values in x, y and the scale in z
__device__ __forceinline__ uint4 load_update(const WideUpdate& u, long long row, int col) {
  const uint8_t* x = u.x + row * u.bytes;
  if (!u.s8) return *reinterpret_cast<const uint4*>(x + 2 * col);
  const S8Run v = load_s8(x, WH, col);
  return make_uint4(v.q.x, v.q.y, __float_as_uint(v.c), 0u);
}
__device__ __forceinline__ void unpack_update(float (&x)[8], const WideUpdate& u, const uint4& v) {
  if (u.s8) unpack_s8(x, S8Run{{v.x, v.y}, __uint_as_float(v.z)});
  else unpack8(x, v);
}

// WRITE: 1 write, 2 the write is not stored, 3 the deferred write, then the write. IN: the streams come in 0 BF16,
// 1 INT8, 2 (WRITE 2 only) as their premix.
template <int WRITE, bool READ2, int IN, bool S8O>
__global__ void __launch_bounds__(WNT, 5) tpf_wide_kernel(const WidePrm p) {
  constexpr int NR = READ2 ? 2 : 1;
  __shared__ float ssq[NR][WNT / 32];
  __shared__ uint32_t top[NR][WNT / 32];
  __shared__ float fk[WS], fw0[WS], fw[WS], fr[NR][WS], fp[WS];  // factors of stream, updates, reads, premix
  const int tid = threadIdx.x, warp = tid >> 5;
  const long long R = blockIdx.x;
  const bool premix = S8O && p.next_rl != nullptr;

  uint4 u0[WJ], u1[WJ], xs[IN == 0 ? WJ : 1][WS];
  S8Run xq[IN != 0 ? WJ : 1][WS];
#pragma unroll
  for (int j = 0; j < WJ; ++j) {
    const int col = 8 * (tid + WNT * j);
    const uint8_t* x = p.st + R * p.st_bytes;
    if constexpr (IN == 2) {
      xq[j][0] = load_s8(x + S8_ROW, WH, col);
    } else {
#pragma unroll
      for (int s = 0; s < WS; ++s) {
        if constexpr (IN == 1) xq[j][s] = load_s8(x, WS * WH, s * WH + col);
        else xs[j][s] = *reinterpret_cast<const uint4*>(x + 2 * (s * WH + col));
      }
    }
    if (WRITE == 3) u0[j] = load_update(p.u0, R, col);
    u1[j] = load_update(p.u, R, col);
  }
  if (tid < WS) {
    const int s = tid;
    const float k = keep_factor(p.w.rl, p.w.forget, s);
    fk[s] = WRITE == 3 ? k * keep_factor(p.w0.rl, p.w0.forget, s) : k;
    if (WRITE == 3) fw0[s] = k * write_factor(p.w0, s);
    fw[s] = write_factor(p.w, s);
#pragma unroll
    for (int i = 0; i < NR; ++i) fr[i][s] = read_factor(p.read_logit[i], s);
    if (premix) fp[s] = read_factor(p.next_logit, s) * keep_factor(p.next_rl, p.next_forget, s);
  }
  __syncthreads();

  uint4 mix[NR][WJ];  // the reads in BF16
  float ss[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) ss[i] = 0.f;
#pragma unroll
  for (int j = 0; j < WJ; ++j) {
    const int col = 8 * (tid + WNT * j);
    float a0[8], a1[8], m[NR][8], pm[8];
    if (WRITE == 3) unpack_update(a0, p.u0, u0[j]);
    unpack_update(a1, p.u, u1[j]);
    if (p.ux.x) {
      float a2[8];
      unpack_update(a2, p.ux, load_update(p.ux, R, col));
#pragma unroll
      for (int e = 0; e < 8; ++e) a1[e] = __fadd_rn(a1[e], a2[e]);
    }
    if constexpr (IN == 2) {
      unpack_s8(m[0], xq[j][0]);
      const float c = fr[0][0] * fw[0] + fr[0][1] * fw[1] + fr[0][2] * fw[2];
#pragma unroll
      for (int e = 0; e < 8; ++e) m[0][e] = __fmaf_rn(a1[e], c, m[0][e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        pm[e] = 0.f;
#pragma unroll
        for (int i = 0; i < NR; ++i) m[i][e] = 0.f;
      }
#pragma unroll
      for (int s = 0; s < WS; ++s) {
        float x[8];
        if constexpr (IN == 1) unpack_s8(x, xq[j][s]);
        else unpack8(x, xs[j][s]);
        const float k = fk[s], w = fw[s], w0 = WRITE == 3 ? fw0[s] : 0.f, g = premix ? fp[s] : 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          x[e] = __fmaf_rn(a1[e], w, __fmul_rn(x[e], k));
          if (WRITE == 3) x[e] = __fmaf_rn(a0[e], w0, x[e]);
          if (S8O) pm[e] = __fmaf_rn(g, x[e], pm[e]);
        }
#pragma unroll
        for (int i = 0; i < NR; ++i) {
          const float f = fr[i][s];
#pragma unroll
          for (int e = 0; e < 8; ++e) m[i][e] = __fmaf_rn(f, x[e], m[i][e]);
        }
        if (WRITE == 2) continue;
        uint8_t* o = p.out + R * (2 * WS * WH);
        if constexpr (S8O) store_s8(o, WS * WH, s * WH + col, x);
        else *reinterpret_cast<uint4*>(o + 2 * (s * WH + col)) = pack8(x);
      }
      if (premix) store_s8(p.out + R * (2 * WS * WH) + S8_ROW, WH, col, pm);
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      mix[i][j] = pack8(m[i]);
      unpack8(m[i], mix[i][j]);
#pragma unroll
      for (int e = 0; e < 8; ++e) ss[i] = __fmaf_rn(m[i][e], m[i][e], ss[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < NR; ++i) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
    if ((tid & 31) == 0) ssq[i][warp] = ss[i];
  }
  __syncthreads();
  uint32_t m3[NR][WJ];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const WideRead& d = p.r[i];
    const float g = rsqrta(__fdiv_rn(ssq[i][0] + ssq[i][1] + ssq[i][2] + ssq[i][3], static_cast<float>(WH)) + d.eps);
    uint32_t mx = 0u;
#pragma unroll
    for (int j = 0; j < WJ; ++j) {
      const int col = 8 * (tid + WNT * j);
      float w[8], y[8];
      unpack8(w, *reinterpret_cast<const uint4*>(d.weight + col));
      unpack8(y, mix[i][j]);
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] = __fmul_rn(__fmul_rn(y[e], g), w[e]);
      const uint4 o = pack8(y);
      if (d.store_normed) *reinterpret_cast<uint4*>(d.normed + R * d.ld + col) = o;
      m3[i][j] = 0u;
      if (d.mode == 0) continue;
      unpack8(y, o);
      m3[i][j] = wide_quant(d, y, R, col);
      mx = max(mx, m3[i][j]);
    }
    if (d.mode != 3) continue;
#pragma unroll
    for (int k = 2; k < 32; k <<= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, k));
    if ((tid & 31) == 0) top[i][warp] = mx;
  }
  if (p.r[0].mode != 3 && (!READ2 || p.r[1].mode != 3)) return;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NR; ++i) {  // NVFP4: token scale 2^k from the row's largest group scale, group scales relative to it
    const WideRead& d = p.r[i];
    if (d.mode != 3) continue;
    const uint32_t mx = max(max(top[i][0], top[i][1]), max(top[i][2], top[i][3]));
    int te = static_cast<int>(mx & 0x7F800000u) - 0x04000000;
    if ((mx & 0x007F0000u) > 0x00600000u) te += 0x00800000;
    te = max(0x00800000, min(0x7F000000, te));
    const float t = __int_as_float(te);
    if (tid == 0) d.ts[R] = t;
#pragma unroll
    for (int j = 0; j < WJ; ++j) {
      const int col = 8 * (tid + WNT * j);
      if (col % 16 == 0)
        d.qs[R * (WH / 16) + col / 16] = static_cast<uint8_t>(e4m3x2(__fdiv_rn(__uint_as_float(m3[i][j]), t), 0.f));
    }
  }
}

template <int WRITE, bool READ2, int IN, bool S8O>
int launch_wide(const WidePrm& p, cudaStream_t stream) {
  tpf_wide_kernel<WRITE, READ2, IN, S8O><<<p.rows, WNT, 0, stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

inline int launch_wide(const WidePrm& p, int write, bool read2, int in, bool s8o, cudaStream_t s) {
  if (write == 2) {
    if (read2 || s8o) return 1;
    return in == 2 ? launch_wide<2, false, 2, false>(p, s)
                   : in ? launch_wide<2, false, 1, false>(p, s) : launch_wide<2, false, 0, false>(p, s);
  }
  if ((write != 1 && write != 3) || in == 2) return 1;
#define TPF_W(W, R)                                                                                            \
  if (write == W && read2 == R)                                                                                \
    return in ? (s8o ? launch_wide<W, R, 1, true>(p, s) : launch_wide<W, R, 1, false>(p, s))                   \
              : (s8o ? launch_wide<W, R, 0, true>(p, s) : launch_wide<W, R, 0, false>(p, s))
  TPF_W(1, false);
  TPF_W(1, true);
  TPF_W(3, false);
  TPF_W(3, true);
#undef TPF_W
  return 1;
}

}  // namespace tpf
