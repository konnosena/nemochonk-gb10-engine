// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Wide-residual pass of large prefill calls: the stream writes, one or two reads with RMSNorm and the quantization to the
// next GEMMs' input formats of wide_hq.py's Triton kernel, same arithmetic (only the FP32 order of the RMS sums differs).
// A CTA of 12 warps handles 4 rows, a thread 8 neighbouring columns of each with 16-byte loads and stores.
#pragma once
#include "tpf_common.cuh"

namespace tpf {

constexpr int WH = 3072, WS = 3;            // row width, streams
constexpr int WNT = WH / 8, WR = 4;         // threads, rows per CTA

// INT8 stream rows (S8): [WS * WH] values, then [WS * WH / 32] BF16 scales, in the first 17/32 of a BF16 row.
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

struct WidePrm {
  const uint8_t* st;            // streams [rows][st_bytes]
  long long st_bytes;
  const __nv_bfloat16 *u0, *u, *ux;  // deferred update (WRITE 3), update, second update or null
  long long ld0, ld, ldx;
  __nv_bfloat16* out;           // new streams [rows][WS * WH]
  const float *wl0, *rl0, *wl, *rl;  // write / retention logits of the deferred and of this write [WS]
  float forget0, forget;
  const float* read_logit[2];
  WideRead r[2];
  int rows;
};

__device__ __forceinline__ float sigmoid(float x) { return __fdiv_rn(1.f, 1.f + expf(-x)); }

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

template <int WRITE, bool READ2, bool S8I, bool S8O>  // WRITE: as in wide_hq.py (1 write, 2 not stored, 3 both writes)
__global__ void __launch_bounds__(WNT, 1) tpf_wide_kernel(const WidePrm p) {
  __shared__ float ssq[2][WR][WNT / 32];
  __shared__ uint32_t top[2][WR][WNT / 32];
  constexpr int NR = READ2 ? 2 : 1;
  const int tid = threadIdx.x, warp = tid >> 5, col = 8 * tid;
  const long long row0 = static_cast<long long>(blockIdx.x) * WR;

  uint4 xs[S8I ? 1 : WR][WS], u0[WR], u1[WR], u2[WR];
  uint2 xq[S8I ? WR : 1][WS];
  __nv_bfloat16 xc[S8I ? WR : 1][WS];
#pragma unroll
  for (int r = 0; r < WR; ++r) {
    const long long R = min(row0 + r, static_cast<long long>(p.rows) - 1);
#pragma unroll
    for (int s = 0; s < WS; ++s) {
      const uint8_t* x = p.st + R * p.st_bytes;
      if constexpr (S8I) {
        xq[r][s] = *reinterpret_cast<const uint2*>(x + s * WH + col);
        xc[r][s] = reinterpret_cast<const __nv_bfloat16*>(x + WS * WH)[(s * WH + col) / 32];
      } else {
        xs[r][s] = *reinterpret_cast<const uint4*>(x + 2 * (s * WH + col));
      }
    }
    if (WRITE == 3) u0[r] = *reinterpret_cast<const uint4*>(p.u0 + R * p.ld0 + col);
    u1[r] = *reinterpret_cast<const uint4*>(p.u + R * p.ld + col);
    u2[r] = p.ux ? *reinterpret_cast<const uint4*>(p.ux + R * p.ldx + col) : make_uint4(0, 0, 0, 0);
  }
  float w0[WS], k0[WS], w1[WS], k1[WS], f[NR][WS];
#pragma unroll
  for (int s = 0; s < WS; ++s) {
    if (WRITE == 3) {
      w0[s] = sigmoid(p.wl0[s]) * 2.f;
      k0[s] = __fmaf_rn(sigmoid(-p.rl0[s]), -p.forget0, 1.f);
    }
    w1[s] = sigmoid(p.wl[s]) * 2.f;
    k1[s] = __fmaf_rn(sigmoid(-p.rl[s]), -p.forget, 1.f);
#pragma unroll
    for (int i = 0; i < NR; ++i) f[i][s] = __bfloat162float(__float2bfloat16(sigmoid(p.read_logit[i][s])));
  }

  uint32_t mix[NR][WR][4];  // the reads, rounded to BF16
#pragma unroll
  for (int r = 0; r < WR; ++r) {
    const long long R = row0 + r;
    const bool on = R < p.rows;
    float a0[8], a1[8], m[NR][8];
    if (WRITE == 3) unpack8(a0, u0[r]);
    unpack8(a1, u1[r]);
    {
      float a2[8];
      unpack8(a2, u2[r]);
#pragma unroll
      for (int e = 0; e < 8; ++e) a1[e] = __fadd_rn(a1[e], a2[e]);
    }
#pragma unroll
    for (int i = 0; i < NR; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) m[i][e] = 0.f;
#pragma unroll
    for (int s = 0; s < WS; ++s) {
      float x[8];
      if constexpr (S8I) {
        const float c = __bfloat162float(xc[r][s]);
        unpack4_s8(x, xq[r][s].x);
        unpack4_s8(x + 4, xq[r][s].y);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = __fmul_rn(x[e], c);
      } else {
        unpack8(x, xs[r][s]);
      }
      if (WRITE == 3) {
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = __fmaf_rn(a0[e], w0[s], __fmul_rn(x[e], k0[s]));
        unpack8(x, pack8(x));
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = __fmaf_rn(a1[e], w1[s], __fmul_rn(x[e], k1[s]));
      const uint4 y = pack8(x);
      unpack8(x, y);
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) m[i][e] = __fmaf_rn(f[i][s], x[e], m[i][e]);
      if (WRITE == 2) continue;
      if constexpr (S8O) {
        float am = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(x[e]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        // one BF16 ulp up, so |x / scale| <= 127
        const __nv_bfloat16 c = __float2bfloat16(am * ((1.f + 0x1p-8f) / 127.f));
        const float cf = __bfloat162float(c), inv = cf > 0.f ? __frcp_rn(cf) : 0.f;
        if (!on) continue;
        uint8_t* o = reinterpret_cast<uint8_t*>(p.out + R * (WS * WH));
        *reinterpret_cast<uint2*>(o + s * WH + col) = make_uint2(s8x4(x, inv), s8x4(x + 4, inv));
        if (col % 32 == 0) reinterpret_cast<__nv_bfloat16*>(o + WS * WH)[(s * WH + col) / 32] = c;
      } else if (on) {
        *reinterpret_cast<uint4*>(p.out + R * (WS * WH) + s * WH + col) = y;
      }
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      const uint4 y = pack8(m[i]);
      mix[i][r][0] = y.x; mix[i][r][1] = y.y; mix[i][r][2] = y.z; mix[i][r][3] = y.w;
      unpack8(m[i], y);
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss = __fmaf_rn(m[i][e], m[i][e], ss);
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if ((tid & 31) == 0) ssq[i][r][warp] = ss;
    }
  }
  __syncthreads();
  uint32_t m3[NR][WR];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const WideRead& d = p.r[i];
    float w[8];
    unpack8(w, *reinterpret_cast<const uint4*>(d.weight + col));
#pragma unroll
    for (int r = 0; r < WR; ++r) {
      const long long R = row0 + r;
      const bool on = R < p.rows;
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < WNT / 32; ++j) ss += ssq[i][r][j];
      const float g = rsqrta(__fdiv_rn(ss, static_cast<float>(WH)) + d.eps);
      float y[8];
      unpack8(y, make_uint4(mix[i][r][0], mix[i][r][1], mix[i][r][2], mix[i][r][3]));
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] = __fmul_rn(__fmul_rn(y[e], g), w[e]);
      const uint4 o = pack8(y);
      if (on && d.store_normed) *reinterpret_cast<uint4*>(d.normed + R * d.ld + col) = o;
      m3[i][r] = 0u;
      if (d.mode == 0) continue;
      unpack8(y, o);
      m3[i][r] = wide_quant(d, y, on ? R : -1, col);
      if (d.mode != 3) continue;
      uint32_t mx = m3[i][r];
#pragma unroll
      for (int k = 2; k < 32; k <<= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, k));
      if ((tid & 31) == 0) top[i][r][warp] = mx;
    }
  }
  if (p.r[0].mode != 3 && (!READ2 || p.r[1].mode != 3)) return;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NR; ++i) {  // NVFP4: token scale 2^k from the row's largest group scale, group scales relative to it
    const WideRead& d = p.r[i];
    if (d.mode != 3) continue;
#pragma unroll
    for (int r = 0; r < WR; ++r) {
      const long long R = row0 + r;
      if (R >= p.rows) break;
      uint32_t mx = 0u;
#pragma unroll
      for (int j = 0; j < WNT / 32; ++j) mx = max(mx, top[i][r][j]);
      int te = static_cast<int>(mx & 0x7F800000u) - 0x04000000;
      if ((mx & 0x007F0000u) > 0x00600000u) te += 0x00800000;
      te = max(0x00800000, min(0x7F000000, te));
      const float t = __int_as_float(te);
      if (tid == 0) d.ts[R] = t;
      if (col % 16 == 0)
        d.qs[R * (WH / 16) + col / 16] = static_cast<uint8_t>(e4m3x2(__fdiv_rn(__uint_as_float(m3[i][r]), t), 0.f));
    }
  }
}

template <int WRITE, bool READ2, bool S8I, bool S8O>
int launch_wide(const WidePrm& p, cudaStream_t stream) {
  tpf_wide_kernel<WRITE, READ2, S8I, S8O><<<(p.rows + WR - 1) / WR, WNT, 0, stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

inline int launch_wide(const WidePrm& p, int write, bool read2, bool s8i, bool s8o, cudaStream_t s) {
  if (write == 2) {
    if (read2 || s8o) return 1;
    return s8i ? launch_wide<2, false, true, false>(p, s) : launch_wide<2, false, false, false>(p, s);
  }
  if (write != 1 && write != 3) return 1;
#define TPF_W(W, R)                                                                                                  \
  if (write == W && read2 == R)                                                                                      \
    return s8i ? (s8o ? launch_wide<W, R, true, true>(p, s) : launch_wide<W, R, true, false>(p, s))                  \
               : (s8o ? launch_wide<W, R, false, true>(p, s) : launch_wide<W, R, false, false>(p, s))
  TPF_W(1, false);
  TPF_W(1, true);
  TPF_W(3, false);
  TPF_W(3, true);
#undef TPF_W
  return 1;
}

}  // namespace tpf
