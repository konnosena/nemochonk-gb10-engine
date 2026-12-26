// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// round 9: phase 1 of the split WY GDP prefill (gdp_wy_prefill.py, _gdp_wy_prep_kernel with
// CONV=1, SOLVE=0) as one CUDA kernel. Per (chunk of 64 Householder steps, head) program, 128 threads:
//   * causal width-4 conv1d + SiLU of the chunk's raw q / k / v columns: each of 88 threads owns 8 columns and walks
//     the chunk's tokens (+3 halo) with all row loads in flight, arithmetic of _conv_tile (fp32 FMAs in tap order,
//     x / (1 + ex2.approx(-x log2 e)) with div.full, bf16) -> the post-conv rows are bit-identical; stored for the
//     recurrent kernel;
//   * k L2 norms, beta, gates and their in-chunk cumsum; A = beta_a exp(g_a - g_b) k_a k_b^T (mma.sync bf16);
//     T = (I + A)^-1 by FLA's 16x16 forward substitution and the 64x64 merge (fp32 FMA dots in FLA's k order);
//   * M = masked, decayed q k^T of the tokens whose last step is in the chunk.
// T / M differ from the Triton kernel only by fp32 rounding (orders of the norm sums, cumsums and the substitution
// sums).
// Q8: q / k come normalized in INT8 + one FP32 scale per vector (../tpf, the fused GDP input GEMM did the conv and the
// norm): no conv, no norm, no post-conv store here.
// Outputs: T scratch [chunks][H][64][64] (lower 16x16 blocks), M scratch [chunks][H][32][64], post q / k / v.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../tpf/tpf_common.cuh"

namespace {

constexpr int KD = 128, VD = 64, NH = 3, BT = 64, NT = 128;
constexpr int KN_LD = 136, A_LD = 68, QN_LD = 136;
constexpr int MAXTOK = 25;  // tokens touched by one chunk (<= 22) + 3 halo rows

struct Prm {
  const __nv_bfloat16 *xq, *xk, *xv;  // raw q / k / v sections (column 0 of each), row stride sx
  long long sx;
  const __nv_bfloat16 *wq, *wk, *wv;  // conv filters of the sections [col][4], row stride sw
  long long sw;
  const __nv_bfloat16 *cq, *ck, *cv;  // conv-state bases of the sections (row 0, col 0)
  long long s_row, s_dim, s_tok;
  const int* sidx;
  const uint8_t* has;
  const int* cu;
  int N;
  const void* dec;
  long long sd;
  int dec_f32;
  const void* bl;
  long long sb;
  int bl_f32;
  const float* a_log;
  const float* dt_bias;
  float lb;
  int has_lb;
  float eps;
  __nv_bfloat16 *pq, *pk, *pv;  // post-conv sections, row stride sp
  long long sp;
  __nv_bfloat16* tsc;
  __nv_bfloat16* msc;
  int H;
  const uint8_t* q8;   // Q8: INT8 q [H][128] then k [H][3][128] of a row, its FP32 scales [4 H] at byte q8s; row stride
  long long s8, q8s;   // s8 bytes
};

struct __align__(16) Smem {
  __nv_bfloat16 kn[BT][KN_LD];  // conv k -> normalized k (bf16)
  __nv_bfloat16 qn[32][QN_LD];  // conv q of the owned tokens -> normalized
  float A[BT][A_LD];            // A (lower blocks); Ai diag blocks in place, Ai off-diag (a, b) at block (b, a)
  float scr[4][16][17];         // per-warp 16x16 temporaries of the merge
  float G[BT], beta[BT], gq[32], gst[BT];
  int valid[BT];
};

__device__ __forceinline__ uint32_t su(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ float bf2f(uint32_t u16) { return __uint_as_float(u16 << 16); }
__device__ __forceinline__ float ldf(const void* p, long long i, int f32) {
  return f32 ? static_cast<const float*>(p)[i] : __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
}
__device__ __forceinline__ float ex2a(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// Triton's fp32 tl.exp: ex2.approx.f32(x * log2 e)
__device__ __forceinline__ float texp(float x) { return ex2a(__fmul_rn(x, 1.4426950408889634f)); }
__device__ __forceinline__ float divfull(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float rsqrta(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float gate(float d, float a_log, float dt_bias, float lb, int has_lb) {
  const float x = __fadd_rn(d, dt_bias);
  const float sp = x <= 20.f ? log1pf(expf(x)) : x;
  float g = __fmul_rn(-expf(a_log), sp);
  if (has_lb) g = fmaxf(g, lb);
  return g;
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// row vec (128 values) of the INT8 q / k section -> bf16
__device__ __forceinline__ void load_q8(__nv_bfloat16* dst, const uint8_t* row, long long q8s, int vec) {
  const float f = __ldg(reinterpret_cast<const float*>(row + q8s) + vec);
  const uint4* src = reinterpret_cast<const uint4*>(row + KD * vec);
  uint4 u[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) u[i] = __ldg(src + i);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t w[4] = {u[i].x, u[i].y, u[i].z, u[i].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t x = w[j] ^ 0x80808080u;
      const uint2 o = make_uint2(tpf::pack2(tpf::s8f<0>(x) * f, tpf::s8f<1>(x) * f),
                                 tpf::pack2(tpf::s8f<2>(x) * f, tpf::s8f<3>(x) * f));
      *reinterpret_cast<uint2*>(dst + 16 * i + 4 * j) = o;
    }
  }
}

// conv of 8 columns over tokens t0 .. t0 + ntok - 1 (t0 = first output token - 3); emit(t, vals[8]) per output token
template <typename Emit>
__device__ __forceinline__ void conv8(const __nv_bfloat16* X, long long sx, const __nv_bfloat16* W, long long sw,
                                      const __nv_bfloat16* S, long long s_dim, long long s_tok, int has, long long bos,
                                      int t0, int ntok, int col, Emit emit) {
  float w[8][4];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uint2 u = *reinterpret_cast<const uint2*>(W + static_cast<long long>(col + e) * sw);
    w[e][0] = bf2f(u.x & 0xFFFFu);
    w[e][1] = bf2f(u.x >> 16);
    w[e][2] = bf2f(u.y & 0xFFFFu);
    w[e][3] = bf2f(u.y >> 16);
  }
  uint4 raw[MAXTOK];
#pragma unroll
  for (int i = 0; i < MAXTOK; ++i) {
    raw[i] = make_uint4(0u, 0u, 0u, 0u);
    const int t = t0 + i;
    if (i < ntok) {
      if (t >= 0) {
        raw[i] = __ldg(reinterpret_cast<const uint4*>(X + (bos + t) * sx + col));
      } else if (has) {
        uint32_t h16[8];
#pragma unroll
        for (int e = 0; e < 8; ++e)
          h16[e] = *reinterpret_cast<const uint16_t*>(S + static_cast<long long>(col + e) * s_dim + (3 + t) * s_tok);
        raw[i] = make_uint4(h16[0] | (h16[1] << 16), h16[2] | (h16[3] << 16), h16[4] | (h16[5] << 16),
                            h16[6] | (h16[7] << 16));
      }
    }
  }
#pragma unroll
  for (int i = 3; i < MAXTOK; ++i) {
    if (i < ntok) {
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 u = raw[i - 3 + j];
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float xv = bf2f(e & 1 ? ww[e >> 1] >> 16 : ww[e >> 1] & 0xFFFFu);
          acc[e] = __fmaf_rn(xv, w[e][j], acc[e]);
        }
      }
      uint32_t o[4];
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const float a0 = acc[e], a1 = acc[e + 1];
        const float y0 = divfull(a0, __fadd_rn(1.f, texp(-a0)));
        const float y1 = divfull(a1, __fadd_rn(1.f, texp(-a1)));
        const __nv_bfloat162 b = __floats2bfloat162_rn(y0, y1);
        o[e >> 1] = *reinterpret_cast<const uint32_t*>(&b);
      }
      emit(t0 + i, make_uint4(o[0], o[1], o[2], o[3]));
    }
  }
}

// out[16][16] (fp32, row stride ldo) = X Y (fp32 FMA dot, k ascending from 0, as Triton's ieee dot); one warp
__device__ __forceinline__ void mm16(const float* X, int ldx, const float* Y, int ldy, float* out, int ldo, int lane,
                                     float sign) {
  const int r = lane >> 1, c0 = (lane & 1) * 8;
  float acc[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float x = X[r * ldx + k];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = __fmaf_rn(x, Y[k * ldy + c0 + e], acc[e]);
  }
  __syncwarp();
#pragma unroll
  for (int e = 0; e < 8; ++e) out[r * ldo + c0 + e] = sign * acc[e];
  __syncwarp();
}

template <bool Q8>
__global__ void __launch_bounds__(NT, 2) wyp_kernel(const Prm p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  const int cg = blockIdx.x, h = blockIdx.y, H = p.H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // chunk -> sequence
  int n = -1, c = 0, bos32 = 0, T = 0;
  {
    int base = 0;
    for (int i = 0; i < p.N; ++i) {
      const int b0 = __ldg(p.cu + i), Ti = __ldg(p.cu + i + 1) - b0;
      const int nc = (Ti * NH + BT - 1) / BT;
      if (cg >= base && cg < base + nc) {
        n = i;
        c = cg - base;
        bos32 = b0;
        T = Ti;
      }
      base += nc;
    }
  }
  if (n < 0) return;
  const long long crow = __ldg(p.sidx + n);
  if (crow < 0) return;
  const int has = __ldg(p.has + n);
  const long long bos = bos32;
  const float a_log = __ldg(p.a_log + h), dt_bias = __ldg(p.dt_bias + h);
  const int s0 = c * BT;
  const int ta = s0 / NH;                  // first token touched (also the first owned q token)
  const int tb = min((s0 + BT - 1) / NH, T - 1);
  const int tqh = min((s0 + BT - 1 - (NH - 1)) / NH, T - 1);  // last owned q token
  const int t0 = ta - 3;

  // ---- conv (threads 0..87), zero the q tile rows / invalid k rows first
  for (int i = tid; i < 32 * (KD / 8); i += NT)
    *reinterpret_cast<uint4*>(&sm.qn[i >> 4][(i & 15) * 8]) = make_uint4(0u, 0u, 0u, 0u);
  for (int i = tid; i < BT * (KD / 8); i += NT) {
    const int r = i >> 4;
    if ((s0 + r) / NH > T - 1) *reinterpret_cast<uint4*>(&sm.kn[r][(i & 15) * 8]) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  if (Q8 && tid < 88) {
    if (tid < BT) {  // k step s0 + tid
      const int s = s0 + tid, t = s / NH;
      if (t < T) load_q8(sm.kn[tid], p.q8 + (bos + t) * p.s8, p.q8s, H + h * NH + s - NH * t);
    } else if (ta + tid - BT <= tqh) {  // q of the owned tokens
      load_q8(sm.qn[tid - BT], p.q8 + (bos + ta + tid - BT) * p.s8, p.q8s, h);
    }
  } else if (tid < 48) {  // k: 8 columns of the head's 3 x 128
    const int col = h * (NH * KD) + 8 * tid, j = tid >> 4, d0 = (tid & 15) * 8;
    conv8(p.xk, p.sx, p.wk, p.sw, p.ck + crow * p.s_row, p.s_dim, p.s_tok, has, bos, t0, tb - t0 + 1, col,
          [&](int t, uint4 v) {
            const int s = NH * t + j - s0;
            if (s >= 0 && s < BT) {
              *reinterpret_cast<uint4*>(&sm.kn[s][d0]) = v;
              if (p.pk != nullptr) *reinterpret_cast<uint4*>(p.pk + (bos + t) * p.sp + col) = v;
            }
          });
  } else if (tid < 72) {  // v: 8 columns of the head's 3 x 64 (round 10: none when pv is null, the recurrent kernel
                          // then convolves v itself)
    if (p.pv != nullptr) {
      const int vg = tid - 48;
      const int col = h * (NH * VD) + 8 * vg, j = vg >> 3;
      conv8(p.xv, p.sx, p.wv, p.sw, p.cv + crow * p.s_row, p.s_dim, p.s_tok, has, bos, t0, tb - t0 + 1, col,
            [&](int t, uint4 v) {
              const int s = NH * t + j - s0;
              if (s >= 0 && s < BT) *reinterpret_cast<uint4*>(p.pv + (bos + t) * p.sp + col) = v;
            });
    }
  } else if (tid < 88) {  // q: 8 columns of the head's 128, owned tokens
    const int qg = tid - 72;
    const int col = h * KD + 8 * qg;
    conv8(p.xq, p.sx, p.wq, p.sw, p.cq + crow * p.s_row, p.s_dim, p.s_tok, has, bos, t0, tqh - t0 + 1, col,
          [&](int t, uint4 v) {
            *reinterpret_cast<uint4*>(&sm.qn[t - ta][8 * qg]) = v;
            if (p.pq != nullptr) *reinterpret_cast<uint4*>(p.pq + (bos + t) * p.sp + col) = v;
          });
  } else {
    // per-step beta / gate (threads 88..127 -> steps), per-token q gate
    for (int i = tid - 88; i < BT; i += NT - 88) {
      const int s = s0 + i, tok = s / NH, j = s - NH * tok;
      const bool valid = tok < T;
      float beta = 0.f, g = 0.f;
      if (valid) {
        const float b = ldf(p.bl, (bos + tok) * p.sb + h * NH + j, p.bl_f32);
        beta = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-b)));
        if (j == 0) g = gate(ldf(p.dec, (bos + tok) * p.sd + h, p.dec_f32), a_log, dt_bias, p.lb, p.has_lb);
      }
      sm.beta[i] = beta;
      sm.gst[i] = g;
      sm.valid[i] = valid;
    }
    for (int r = tid - 88; r < 32; r += NT - 88) {
      const int tq = ta + r;
      const bool fq = tq <= tqh && tq * NH >= s0;
      sm.gq[r] = fq ? gate(ldf(p.dec, (bos + tq) * p.sd + h, p.dec_f32), a_log, dt_bias, p.lb, p.has_lb) : 0.f;
    }
  }
  __syncthreads();

  // ---- k / q norms (2 threads per row), cumsums (warp 3)
  if (!Q8) {
    const int r = tid >> 1, half = tid & 1;  // rows 0..63
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < 64; d += 2) {
      const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&sm.kn[r][64 * half + d]);
      const float a = __low2float(v), b = __high2float(v);
      ss = __fmaf_rn(a, a, ss);
      ss = __fmaf_rn(b, b, ss);
    }
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
    const float rs = rsqrta(__fadd_rn(ss, p.eps));
#pragma unroll
    for (int d = 0; d < 64; d += 2) {
      __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&sm.kn[r][64 * half + d]);
      const __nv_bfloat162 v = *q2;
      *q2 = __floats2bfloat162_rn(__fmul_rn(__low2float(v), rs), __fmul_rn(__high2float(v), rs));
    }
    if (tid < 64) {  // q rows 0..31
      const int rq = tid >> 1;
      float sq = 0.f;
#pragma unroll
      for (int d = 0; d < 64; d += 2) {
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&sm.qn[rq][64 * half + d]);
        const float a = __low2float(v), b = __high2float(v);
        sq = __fmaf_rn(a, a, sq);
        sq = __fmaf_rn(b, b, sq);
      }
      sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 1));
      const float rq_s = rsqrta(__fadd_rn(sq, p.eps));
#pragma unroll
      for (int d = 0; d < 64; d += 2) {
        __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&sm.qn[rq][64 * half + d]);
        const __nv_bfloat162 v = *q2;
        *q2 = __floats2bfloat162_rn(__fmul_rn(__low2float(v), rq_s), __fmul_rn(__high2float(v), rq_s));
      }
    }
  }
  {
    if (warp == 3) {
      // step cumsum: lane owns steps 2 lane, 2 lane + 1
      const float g0 = sm.gst[2 * lane], g1 = sm.gst[2 * lane + 1];
      const float s1 = __fadd_rn(g0, g1);
      float x = s1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x = __fadd_rn(y, x);
      }
      const float excl = __fsub_rn(x, s1);
      sm.G[2 * lane] = lane ? __fadd_rn(excl, g0) : g0;
      sm.G[2 * lane + 1] = x;
      // token cumsum of the q gates
      float z = sm.gq[lane];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, z, o);
        if (lane >= o) z = __fadd_rn(y, z);
      }
      __syncwarp();
      sm.gq[lane] = z;
    }
  }
  __syncthreads();

  const int g = lane >> 2, q4 = lane & 3;
  // ---- A = beta_a exp(G_a - G_b) k_a k_b^T for the lower blocks: warp w = row block w, column blocks 0..w
  {
    const int m0 = 16 * warp;
    uint32_t af[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) ldsm4(af[ks], &sm.kn[m0 + (lane & 15)][16 * ks + 8 * (lane >> 4)]);
    for (int nb = 0; nb <= warp; ++nb) {
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t b[4];
        ldsm4(b, &sm.kn[16 * nb + (lane & 7) + 8 * (lane >> 4)][16 * ks + 8 * ((lane >> 3) & 1)]);
        mma16816(acc[0], af[ks], b[0], b[1]);
        mma16816(acc[1], af[ks], b[2], b[3]);
      }
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = m0 + g + 8 * (e >> 1), cc = 16 * nb + 8 * t + 2 * q4 + (e & 1);
          float v = __fmul_rn(__fmul_rn(acc[t][e], texp(__fsub_rn(sm.G[r], sm.G[cc]))), sm.beta[r]);
          if (nb == warp && !(r > cc)) v = 0.f;
          sm.A[r][cc] = v;
        }
    }
  }
  __syncthreads();

  // ---- diagonal blocks: forward substitution (warp w -> block w, lane l < 16 -> column l)
  {
    const int b0 = 16 * warp, l = lane & 15;
    float ai[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) ai[r] = -sm.A[b0 + r][b0 + l];
#pragma unroll
    for (int i = 2; i < 16; ++i) {
      float s = 0.f;
#pragma unroll
      for (int r = 0; r < i; ++r) s = __fmaf_rn(-sm.A[b0 + i][b0 + r], ai[r], s);
      ai[i] = __fadd_rn(-sm.A[b0 + i][b0 + l], s);
    }
    ai[l] = __fadd_rn(ai[l], 1.f);
    __syncwarp();
    if (lane < 16) {
#pragma unroll
      for (int r = 0; r < 16; ++r) sm.A[b0 + r][b0 + l] = ai[r];
    }
  }
  __syncthreads();
  // ---- merges (Ai_ab stored at block (b, a)); level 1: Ai21, Ai32, Ai43
#define BLK(a, b) (&sm.A[16 * (a)][16 * (b)])
  if (warp >= 1) {
    const int a = warp, b = warp - 1;  // Ai_ab = -(Ai_aa A_ab) Ai_bb
    mm16(BLK(a, a), A_LD, BLK(a, b), A_LD, &sm.scr[warp][0][0], 17, lane, 1.f);
    mm16(&sm.scr[warp][0][0], 17, BLK(b, b), A_LD, BLK(b, a), A_LD, lane, -1.f);
  }
  __syncthreads();
  if (warp == 1 || warp == 2) {
    // Ai31 = -Ai33 (A31 Ai11 + A32 Ai21); Ai42 = -Ai44 (A42 Ai22 + A43 Ai32)
    const int a = warp + 1, b = warp - 1;  // (3, 1) / (4, 2) in 1-based blocks -> 0-based (2, 0) / (3, 1)
    float* t1 = &sm.scr[warp][0][0];
    float* t2 = &sm.scr[warp == 1 ? 0 : 3][0][0];
    mm16(BLK(a, b), A_LD, BLK(b, b), A_LD, t1, 17, lane, 1.f);          // A_ab Ai_bb
    mm16(BLK(a, b + 1), A_LD, BLK(b, b + 1), A_LD, t2, 17, lane, 1.f);  // A_a(b+1) Ai_(b+1)b  (Ai_(b+1)b at (b, b+1))
    {
      const int r = lane >> 1, c0 = (lane & 1) * 8;
#pragma unroll
      for (int e = 0; e < 8; ++e) t1[r * 17 + c0 + e] = __fadd_rn(t1[r * 17 + c0 + e], t2[r * 17 + c0 + e]);
      __syncwarp();
    }
    mm16(BLK(a, a), A_LD, t1, 17, BLK(b, a), A_LD, lane, -1.f);
  }
  __syncthreads();
  if (warp == 0) {
    // Ai41 = -Ai44 ((A41 Ai11 + A42 Ai21) + A43 Ai31)
    float* t1 = &sm.scr[0][0][0];
    float* t2 = &sm.scr[1][0][0];
    mm16(BLK(3, 0), A_LD, BLK(0, 0), A_LD, t1, 17, lane, 1.f);
    mm16(BLK(3, 1), A_LD, BLK(0, 1), A_LD, t2, 17, lane, 1.f);
    const int r = lane >> 1, c0 = (lane & 1) * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) t1[r * 17 + c0 + e] = __fadd_rn(t1[r * 17 + c0 + e], t2[r * 17 + c0 + e]);
    __syncwarp();
    mm16(BLK(3, 2), A_LD, BLK(0, 2), A_LD, t2, 17, lane, 1.f);
#pragma unroll
    for (int e = 0; e < 8; ++e) t1[r * 17 + c0 + e] = __fadd_rn(t1[r * 17 + c0 + e], t2[r * 17 + c0 + e]);
    __syncwarp();
    mm16(BLK(3, 3), A_LD, t1, 17, BLK(0, 3), A_LD, lane, -1.f);
  } else {
    // ---- M = masked decayed q k^T (warps 1..3 share the 2 x 8 tiles: 16 n8 tiles / 3 warps)
  }
  // M on all warps after the merge (simple)
  __syncthreads();
  {
    const int mt = warp & 1, nb0 = 4 * (warp >> 1);  // n8 tiles nb0 .. nb0 + 3
    uint32_t af[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) ldsm4(af[ks], &sm.qn[16 * mt + (lane & 15)][16 * ks + 8 * (lane >> 4)]);
    float acc[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int t2 = 0; t2 < 2; ++t2) {
        uint32_t b[4];
        ldsm4(b, &sm.kn[8 * (nb0 + 2 * t2) + (lane & 7) + 8 * (lane >> 4)][16 * ks + 8 * ((lane >> 3) & 1)]);
        mma16816(acc[2 * t2], af[ks], b[0], b[1]);
        mma16816(acc[2 * t2 + 1], af[ks], b[2], b[3]);
      }
    }
    __nv_bfloat16* mb = p.msc + (static_cast<long long>(cg) * H + h) * (32 * BT);
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int r = 16 * mt + g + 8 * hf, cc = 8 * (nb0 + t) + 2 * q4;
        const int tq = ta + r;
        const int sq_last = tq * NH + (NH - 1);
        float v[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int col = cc + e;
          const float m = __fmul_rn(acc[t][2 * hf + e], texp(__fsub_rn(sm.gq[r], sm.G[col])));
          v[e] = (s0 + col <= sq_last && sm.valid[col]) ? m : 0.f;
        }
        // round 10: rows >= 24 not stored (a chunk owns <= 22 q tokens; the recurrent kernels mask the outputs of
        // rows past the owned ones, and the CUDA one loads only rows < 24)
        if (r < 24) *reinterpret_cast<__nv_bfloat162*>(mb + r * BT + cc) = __floats2bfloat162_rn(v[0], v[1]);
      }
  }
  // ---- T store (bf16, the 10 lower blocks; Ai_ab read from block (b, a))
  {
    __nv_bfloat16* tb_ = p.tsc + (static_cast<long long>(cg) * H + h) * (BT * BT);
    for (int i = tid; i < 10 * 128; i += NT) {
      const int blk = i >> 7, w = i & 127, r = w >> 3, c2 = (w & 7) * 2;
      // blk -> (a, b): 0:(0,0) 1:(1,0) 2:(1,1) 3:(2,0) 4:(2,1) 5:(2,2) 6:(3,0) 7:(3,1) 8:(3,2) 9:(3,3)
      const int a = blk == 0 ? 0 : blk < 3 ? 1 : blk < 6 ? 2 : 3;
      const int b = blk - (a * (a + 1)) / 2;
      const float* src = a == b ? BLK(a, a) : BLK(b, a);
      const float v0 = src[r * A_LD + c2], v1 = src[r * A_LD + c2 + 1];
      *reinterpret_cast<__nv_bfloat162*>(tb_ + (16 * a + r) * BT + 16 * b + c2) = __floats2bfloat162_rn(v0, v1);
    }
  }
#undef BLK
}

}  // namespace

extern "C" {

int wyp_smem() { return static_cast<int>(sizeof(Smem)); }

int wyp_launch(const void* xq, const void* xk, const void* xv, long long sx, const void* wq, const void* wk,
               const void* wv, long long sw, const void* cq, const void* ck, const void* cv, long long s_row,
               long long s_dim, long long s_tok, const void* sidx, const void* has, const void* cu, int N,
               const void* dec, long long sd, int dec_f32, const void* bl, long long sb, int bl_f32,
               const void* a_log, const void* dt_bias, float lb, int has_lb, float eps, void* pq, void* pk, void* pv,
               long long sp, void* tsc, void* msc, int H, int nchunks, const void* q8, long long s8, long long q8s,
               void* stream) {
  static bool attr = false;
  const int smem = static_cast<int>(sizeof(Smem));
  if (!attr) {
    if (cudaFuncSetAttribute(wyp_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        cudaFuncSetAttribute(wyp_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
      return 3;
    attr = true;
  }
  Prm p;
  p.xq = static_cast<const __nv_bfloat16*>(xq);
  p.xk = static_cast<const __nv_bfloat16*>(xk);
  p.xv = static_cast<const __nv_bfloat16*>(xv);
  p.sx = sx;
  p.wq = static_cast<const __nv_bfloat16*>(wq);
  p.wk = static_cast<const __nv_bfloat16*>(wk);
  p.wv = static_cast<const __nv_bfloat16*>(wv);
  p.sw = sw;
  p.cq = static_cast<const __nv_bfloat16*>(cq);
  p.ck = static_cast<const __nv_bfloat16*>(ck);
  p.cv = static_cast<const __nv_bfloat16*>(cv);
  p.s_row = s_row;
  p.s_dim = s_dim;
  p.s_tok = s_tok;
  p.sidx = static_cast<const int*>(sidx);
  p.has = static_cast<const uint8_t*>(has);
  p.cu = static_cast<const int*>(cu);
  p.N = N;
  p.dec = dec;
  p.sd = sd;
  p.dec_f32 = dec_f32;
  p.bl = bl;
  p.sb = sb;
  p.bl_f32 = bl_f32;
  p.a_log = static_cast<const float*>(a_log);
  p.dt_bias = static_cast<const float*>(dt_bias);
  p.lb = lb;
  p.has_lb = has_lb;
  p.eps = eps;
  p.pq = static_cast<__nv_bfloat16*>(pq);
  p.pk = static_cast<__nv_bfloat16*>(pk);
  p.pv = static_cast<__nv_bfloat16*>(pv);
  p.sp = sp;
  p.tsc = static_cast<__nv_bfloat16*>(tsc);
  p.msc = static_cast<__nv_bfloat16*>(msc);
  p.H = H;
  p.q8 = static_cast<const uint8_t*>(q8);
  p.s8 = s8;
  p.q8s = q8s;
  if (q8 != nullptr) wyp_kernel<true><<<dim3(nchunks, H), NT, smem, static_cast<cudaStream_t>(stream)>>>(p);
  else wyp_kernel<false><<<dim3(nchunks, H), NT, smem, static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

}  // extern "C"
