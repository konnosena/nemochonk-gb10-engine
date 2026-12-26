// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// round 10: phase 2 of the split WY GDP prefill (gdp_wy_prefill.py, _gdp_wy_recur_pf_kernel with
// VCONV) as one CUDA kernel. Per (V half iv, head, sequence) program, 128 threads (4 warps), the sequence's chunks of
// 64 Householder steps in order, the state S (32 v x 128 k, fp32) in MMA accumulators:
//   * raw k / v / q rows (+3 halo; KC / QC: k / q convolved here as _conv_tile, else the prep's post-conv k / q
//     rows), T / M scratch arrive by cp.async one chunk ahead of their consumer;
//   * k / q L2 norms, beta, gates and their cumsums, kb = (kn beta) exp(g), vb = v~ beta (bf16, as the Triton kernel);
//   * w = T kb, u = T vb (mma.sync bf16, T block-lower-triangular), vn = u - w S^T (w reused from the accumulators as
//     A fragments), o = (qn S^T) exp(gq) scale + (M vn) scale, S = S exp(g_last) + (kn^T vd)^T.
// Same formulas and roundings as the Triton kernel except the fp32 summation orders of the norms / cumsums / dots
// (not bit-identical).
// Q8: q / k arrive normalized in INT8 + one FP32 scale per vector and v post-conv (../tpf, the fused GDP input GEMM).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../tpf/tpf_common.cuh"

namespace {

constexpr int KD = 128, VD = 64, BV = 32, NH = 3, BT = 64, NT = 128;
constexpr int K_LD = KD + 8;     // bf16 row stride of k / kb / q tiles
constexpr int T_LD = BT + 8;     // T / M tiles
constexpr int V_LD = BV + 8;     // vb / vnb / vd tiles
constexpr int VR = 25;           // raw v rows per chunk (<= 22 tokens + 3 halo)
constexpr int QR = 24;           // owned q rows kept (<= 22)
constexpr int KX_LD = NH * KD + 8;  // raw k row (the head's 3 x 128) + pad

struct Prm {
  const __nv_bfloat16* q;  long long sq;   // post-conv q [T][H][128] (!QC)
  const __nv_bfloat16* k;  long long sk;   // post-conv k [T][H][3][128] (!KC)
  const __nv_bfloat16* xq; const __nv_bfloat16* xk;
  const __nv_bfloat16* xv; long long sx;   // raw q / k / v sections (col 0), row stride sx
  const __nv_bfloat16* wq; const __nv_bfloat16* wk;
  const __nv_bfloat16* wv; long long sw;   // q / k / v conv filters [col][4]
  const __nv_bfloat16* cq; const __nv_bfloat16* cks;
  const __nv_bfloat16* cv; long long cs_row, cs_dim, cs_tok;  // q / k / v conv-state bases (row 0, col 0)
  const void* dec; long long sd; int dec_f32;
  const void* bl;  long long sb; int bl_f32;
  const float* a_log; const float* dt_bias; float lb; int has_lb; float scale; float eps;
  __nv_bfloat16* out; long long so;        // [T][H][64]
  const __nv_bfloat16* tsc; const __nv_bfloat16* msc;
  float* st; long long st_row, st_head;    // fp32 state [rows][H][64][128]
  const int* sidx; const uint8_t* has; const int* cu; int N;
  const int* ck; float* ckst; long long ck_row, ck_head;
  int H;
  const uint8_t* q8;   // Q8: INT8 q [H][128] then k [H][3][128] of a row, its FP32 scales [4 H] at byte q8s; row stride
  long long s8, q8s;   // s8 bytes; xv is then the post-conv v section
};

struct __align__(16) Smem {
  __nv_bfloat16 k[BT][K_LD];       // kn (KC: conv output; else post k rows of even chunks, normalized in place)
  __nv_bfloat16 kx[VR * KX_LD];    // KC: raw k rows (tokens ta - 3 ..); else post k rows of odd chunks ([BT][K_LD])
  __nv_bfloat16 kb[BT][K_LD];      // kb; vd ([BT][V_LD]) once the w / u MMA has consumed kb
  __nv_bfloat16 vraw[VR][NH * BV];
  __nv_bfloat16 tm[BT][T_LD];
  __nv_bfloat16 q[QR + 1][K_LD];   // QC: raw q rows (tokens ta - 3 ..) -> qn rows; else post q rows -> qn
  __nv_bfloat16 mq[QR][T_LD];
  __nv_bfloat16 vbx[BT][V_LD];     // vb, then vnb
  __nv_bfloat16 sb[BV][K_LD];      // bf16 S (rows v, cols k)
  __nv_bfloat16 zero[K_LD];
  uint32_t blw[BT];                // raw words of the beta logits / decays (bf16: half selected by the address)
  uint32_t dcw[QR];
  float wv[NH][BV][4];
  float beta[BT], eg[BT], gd[BT], gst[BT], gq[32], egq[32];
  float tot[2];
};

__device__ __forceinline__ uint32_t su(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ float bf2f(uint32_t u16) { return __uint_as_float(u16 << 16); }
__device__ __forceinline__ float ex2a(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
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
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b);
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 16-byte async copy, zero-filled when !ok
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(su(dst)), "l"(src), "r"(ok ? 4 : 0) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

// a bf16 / fp32 scalar (element i of base) through the aligned 4-byte word copied for it
__device__ __forceinline__ uintptr_t elem_addr(const void* base, long long i, int f32) {
  return f32 ? reinterpret_cast<uintptr_t>(static_cast<const float*>(base) + i)
             : reinterpret_cast<uintptr_t>(static_cast<const __nv_bfloat16*>(base) + i);
}
__device__ __forceinline__ const void* word_addr(const void* base, long long i, int f32) {
  return reinterpret_cast<const void*>(elem_addr(base, i, f32) & ~uintptr_t(3));
}
__device__ __forceinline__ float word_val(uint32_t w, const void* base, long long i, int f32) {
  if (f32) return __uint_as_float(w);
  return bf2f((elem_addr(base, i, f32) & 2) ? (w >> 16) : (w & 0xFFFFu));
}

struct Geo {
  int s0, ta, tb, nq;  // first step, first / last token touched, owned q rows (tokens ta .. ta + nq - 1)
};
__device__ __forceinline__ Geo geo(int c, int T) {
  Geo g;
  g.s0 = c * BT;
  g.ta = g.s0 / NH;
  g.tb = min((g.s0 + BT - 1) / NH, T - 1);
  const int th = min((g.s0 + BT - 1 - (NH - 1)) / NH, T - 1);
  g.nq = max(th - g.ta + 1, 0);
  return g;
}

// conv (fp32 FMA over the 4 taps from zero, silu, bf16) of 8 columns: x0..x3 = the tap rows (bf16 x 8), w[e][tap]
__device__ __forceinline__ uint4 conv8x(const uint4 x0, const uint4 x1, const uint4 x2, const uint4 x3,
                                       const float (*w)[4]) {
  const uint4 xs[4] = {x0, x1, x2, x3};
  float acc[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll
  for (int tap = 0; tap < 4; ++tap) {
    const uint32_t ww[4] = {xs[tap].x, xs[tap].y, xs[tap].z, xs[tap].w};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xv = bf2f(e & 1 ? ww[e >> 1] >> 16 : ww[e >> 1] & 0xFFFFu);
      acc[e] = __fmaf_rn(xv, w[e][tap], acc[e]);
    }
  }
  uint32_t o[4];
#pragma unroll
  for (int e = 0; e < 8; e += 2) {
    const float y0 = divfull(acc[e], __fadd_rn(1.f, texp(-acc[e])));
    const float y1 = divfull(acc[e + 1], __fadd_rn(1.f, texp(-acc[e + 1])));
    o[e >> 1] = pack2(y0, y1);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}
__device__ __forceinline__ float sumsq8(const uint4 u) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float a = bf2f(w[e] & 0xFFFFu), b = bf2f(w[e] >> 16);
    ss = __fmaf_rn(a, a, ss);
    ss = __fmaf_rn(b, b, ss);
  }
  return ss;
}
__device__ __forceinline__ uint4 scale8(const uint4 u, float f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
  uint32_t o[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) o[e] = pack2(__fmul_rn(bf2f(w[e] & 0xFFFFu), f), __fmul_rn(bf2f(w[e] >> 16), f));
  return make_uint4(o[0], o[1], o[2], o[3]);
}
__device__ __forceinline__ uint4 scale8b(const uint4 u, float f1, float f2) {  // (x f1) f2
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
  uint32_t o[4];
#pragma unroll
  for (int e = 0; e < 4; ++e)
    o[e] = pack2(__fmul_rn(__fmul_rn(bf2f(w[e] & 0xFFFFu), f1), f2), __fmul_rn(__fmul_rn(bf2f(w[e] >> 16), f1), f2));
  return make_uint4(o[0], o[1], o[2], o[3]);
}
__device__ __forceinline__ void ldw8(float (*w)[4], const __nv_bfloat16* W, long long sw, long long col) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(W + (col + e) * sw));
    w[e][0] = bf2f(u.x & 0xFFFFu);
    w[e][1] = bf2f(u.x >> 16);
    w[e][2] = bf2f(u.y & 0xFFFFu);
    w[e][3] = bf2f(u.y >> 16);
  }
}
// 8 conv-state slots (t < 0) of 8 strided columns as one uint4
__device__ __forceinline__ uint4 state8(const __nv_bfloat16* S, long long s_dim, long long s_tok, long long col, int t,
                                        int has) {
  uint32_t h16[8];
#pragma unroll
  for (int e = 0; e < 8; ++e)
    h16[e] = has ? *reinterpret_cast<const uint16_t*>(S + (col + e) * s_dim + (3 + t) * s_tok) : 0u;
  return make_uint4(h16[0] | (h16[1] << 16), h16[2] | (h16[3] << 16), h16[4] | (h16[5] << 16), h16[6] | (h16[7] << 16));
}

// 64 INT8 values x f -> bf16 at d1, and those x be x ee -> d2
template <bool TWO>
__device__ __forceinline__ void cvt_q8(const uint8_t* src, float f, __nv_bfloat16* d1, float be, float ee,
                                       __nv_bfloat16* d2) {
#pragma unroll
  for (int i = 0; i < 64; i += 16) {
    const uint4 u = *reinterpret_cast<const uint4*>(src + i);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    uint32_t o[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t x = w[j] ^ 0x80808080u;
      o[2 * j] = pack2(tpf::s8f<0>(x) * f, tpf::s8f<1>(x) * f);
      o[2 * j + 1] = pack2(tpf::s8f<2>(x) * f, tpf::s8f<3>(x) * f);
    }
    const uint4 a = make_uint4(o[0], o[1], o[2], o[3]), b = make_uint4(o[4], o[5], o[6], o[7]);
    *reinterpret_cast<uint4*>(d1 + i) = a;
    *reinterpret_cast<uint4*>(d1 + i + 8) = b;
    if (TWO) {
      *reinterpret_cast<uint4*>(d2 + i) = scale8b(a, be, ee);
      *reinterpret_cast<uint4*>(d2 + i + 8) = scale8b(b, be, ee);
    }
  }
}

template <bool KC, bool QC, bool Q8>
__global__ void __launch_bounds__(NT, 1) wyr_kernel(const Prm p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  typedef __nv_bfloat16 KRow[K_LD];
  typedef __nv_bfloat16 VRow[V_LD];
  VRow* vd = reinterpret_cast<VRow*>(&sm.kb[0][0]);
  constexpr int L8 = KD + 16;  // Q8 staging rows: 128 INT8 + the scale, in the unused kx buffer
  uint8_t* k8 = reinterpret_cast<uint8_t*>(sm.kx);
  uint8_t* sq8 = k8 + BT * L8;
  const int iv = blockIdx.x, h = blockIdx.y, n = blockIdx.z, H = p.H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  int cg0 = 0;
  for (int m = 0; m < n; ++m) cg0 += ((__ldg(p.cu + m + 1) - __ldg(p.cu + m)) * NH + BT - 1) / BT;
  const long long bos = __ldg(p.cu + n);
  const int T = __ldg(p.cu + n + 1) - static_cast<int>(bos);
  const long long row = __ldg(p.sidx + n);
  if (row < 0 || T <= 0) return;
  const int has = __ldg(p.has + n);
  const float a_log = __ldg(p.a_log + h), dt_bias = __ldg(p.dt_bias + h);
  const int NTc = (T * NH + BT - 1) / BT;
  const int ckc = __ldg(p.ck + n);
  const __nv_bfloat16* cvr = p.cv + row * p.cs_row;
  const __nv_bfloat16* ckr = p.cks + row * p.cs_row;
  const __nv_bfloat16* cqr = p.cq + row * p.cs_row;

  // ---- one-time: zero row, T upper blocks of the tile (never copied), conv filters of this program's v columns
  for (int i = tid; i < K_LD; i += NT) sm.zero[i] = __float2bfloat16(0.f);
  for (int i = tid; i < BT * BT; i += NT) {
    const int r = i / BT, cc = i % BT;
    if ((cc >> 4) > (r >> 4)) sm.tm[r][cc] = __float2bfloat16(0.f);
  }
  for (int i = tid; !Q8 && i < NH * BV * 4; i += NT) {
    const int j = i / (BV * 4), cc = (i / 4) % BV, tap = i % 4;
    const long long col = static_cast<long long>(h * NH + j) * VD + BV * iv + cc;
    sm.wv[j][cc][tap] = __bfloat162float(p.wv[col * p.sw + tap]);
  }

  // ---- async loads of chunk c: KV = k rows (raw + halo, or post k into the parity buffer) + raw v + beta / decay
  // words, TM = T, QM = q rows (raw + halo, or post q) + M
  auto load_kv = [&](int c) {
    const Geo G = geo(c, T);
    if (KC) {
      for (int i = tid; i < VR * (NH * KD / 8); i += NT) {
        const int r = i / (NH * KD / 8), part = i % (NH * KD / 8), t = G.ta - 3 + r;
        const long long col = static_cast<long long>(h) * (NH * KD) + 8 * part;
        __nv_bfloat16* dst = &sm.kx[r * KX_LD + 8 * part];
        if (c < NTc && t < 0) {
          *reinterpret_cast<uint4*>(dst) = state8(ckr, p.cs_dim, p.cs_tok, col, t, has);
        } else {
          const bool ok = c < NTc && t >= 0 && t <= G.tb;
          cp16(dst, p.xk + (bos + (ok ? t : 0)) * p.sx + col, ok);
        }
      }
    } else if (Q8) {
      for (int i = tid; i < BT * 8; i += NT) {
        const int r = i >> 3, part = i & 7, s = G.s0 + r, t = s / NH, vec = H + h * NH + s - NH * t;
        const bool ok = c < NTc && t < T;
        const uint8_t* row = p.q8 + (bos + (ok ? t : 0)) * p.s8;
        cp16(k8 + r * L8 + 16 * part, row + vec * KD + 16 * part, ok);
        if (part == 0) cp4(k8 + r * L8 + KD, row + p.q8s + 4 * vec, ok);
      }
    } else {
      KRow* kbuf = (c & 1) ? reinterpret_cast<KRow*>(sm.kx) : sm.k;
      for (int i = tid; i < BT * 16; i += NT) {
        const int r = i >> 4, part = i & 15, s = G.s0 + r, t = s / NH, j = s - NH * t;
        const bool ok = c < NTc && t < T;
        const __nv_bfloat16* src = p.k + (bos + (ok ? t : 0)) * p.sk + (h * NH + j) * KD + 8 * part;
        cp16(&kbuf[r][8 * part], src, ok);
      }
    }
    for (int i = tid; i < VR * NH * 4; i += NT) {
      const int r = i / (NH * 4), j = (i / 4) % NH, part = i % 4, t = G.ta - 3 + r;
      const long long col = static_cast<long long>(h * NH + j) * VD + BV * iv + 8 * part;
      __nv_bfloat16* dst = &sm.vraw[r][j * BV + 8 * part];
      if (!Q8 && c < NTc && t < 0) {  // conv-state slots (strided columns): plain loads, first chunk only
        *reinterpret_cast<uint4*>(dst) = state8(cvr, p.cs_dim, p.cs_tok, col, t, has);
      } else {
        const bool ok = c < NTc && t >= (Q8 ? G.ta : 0) && t <= G.tb;
        cp16(dst, p.xv + (bos + (ok ? t : 0)) * p.sx + col, ok);
      }
    }
    if (tid < BT) {
      const int s = G.s0 + tid, t = s / NH, j = s - NH * t;
      const bool ok = c < NTc && t < T;
      const long long ei = (bos + (ok ? t : 0)) * p.sb + h * NH + j;
      cp4(&sm.blw[tid], word_addr(p.bl, ei, p.bl_f32), ok);
    } else if (tid < BT + QR) {
      const int t = G.ta + tid - BT;
      const bool ok = c < NTc && t < T;
      const long long ei = (bos + (ok ? t : 0)) * p.sd + h;
      cp4(&sm.dcw[tid - BT], word_addr(p.dec, ei, p.dec_f32), ok);
    }
  };
  auto load_t = [&](int c) {
    const long long cg = cg0 + (c < NTc ? c : 0);
    for (int i = tid; i < 10 * 16 * 2; i += NT) {  // the 10 lower 16 x 16 blocks, 2 x 16 B per block row
      const int blk = i >> 5, rr = (i >> 1) & 15, half = i & 1;
      const int a = blk < 1 ? 0 : blk < 3 ? 1 : blk < 6 ? 2 : 3;
      const int b = blk - a * (a + 1) / 2;
      const int r = 16 * a + rr, cc = 16 * b + 8 * half;
      cp16(&sm.tm[r][cc], p.tsc + ((cg * H + h) * BT + r) * BT + cc, c < NTc);
    }
  };
  auto load_q = [&](int c) {
    const Geo G = geo(c, T);
    const long long cg = cg0 + (c < NTc ? c : 0);
    if (QC) {
      for (int i = tid; i < (QR + 1) * 16; i += NT) {
        const int r = i >> 4, part = i & 15, t = G.ta - 3 + r;
        const long long col = static_cast<long long>(h) * KD + 8 * part;
        if (c < NTc && t < 0) {
          *reinterpret_cast<uint4*>(&sm.q[r][8 * part]) = state8(cqr, p.cs_dim, p.cs_tok, col, t, has);
        } else {
          const bool ok = c < NTc && t >= 0 && r - 3 < G.nq;
          cp16(&sm.q[r][8 * part], p.xq + (bos + (ok ? t : 0)) * p.sx + col, ok);
        }
      }
    } else if (Q8) {
      for (int i = tid; i < QR * 8; i += NT) {
        const int r = i >> 3, part = i & 7;
        const bool ok = c < NTc && r < G.nq;
        const uint8_t* row = p.q8 + (bos + (ok ? G.ta + r : 0)) * p.s8;
        cp16(sq8 + r * L8 + 16 * part, row + h * KD + 16 * part, ok);
        if (part == 0) cp4(sq8 + r * L8 + KD, row + p.q8s + 4 * h, ok);
      }
    } else {
      for (int i = tid; i < QR * 16; i += NT) {
        const int r = i >> 4, part = i & 15;
        const bool ok = c < NTc && r < G.nq;
        cp16(&sm.q[r][8 * part], p.q + (bos + (ok ? G.ta + r : 0)) * p.sq + h * KD + 8 * part, ok);
      }
    }
    for (int i = tid; i < QR * 8; i += NT) {
      const int r = i >> 3, part = i & 7;
      cp16(&sm.mq[r][8 * part], p.msc + ((cg * H + h) * 32 + r) * BT + 8 * part, c < NTc);
    }
  };

  // ---- state -> accumulators: S^T rows k = 32 warp + 16 mm + g (+8), cols v = 8 nt + 2 q (+1)
  float sacc[2][4][4];
  {
    const float* sp = p.st + row * p.st_row + h * p.st_head;
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kk = 32 * warp + 16 * mm + g8 + 8 * (e >> 1), vv = BV * iv + 8 * nt + 2 * q4 + (e & 1);
          sacc[mm][nt][e] = has ? sp[static_cast<long long>(vv) * KD + kk] : 0.f;
        }
  }
  auto write_sb = [&]() {
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kk = 32 * warp + 16 * mm + g8 + 8 * (e >> 1), vv = 8 * nt + 2 * q4 + (e & 1);
          sm.sb[vv][kk] = __float2bfloat16(sacc[mm][nt][e]);
        }
  };
  write_sb();

  load_kv(0);
  commit();
  load_t(0);
  commit();
  load_q(0);
  commit();

  for (int c = 0; c < NTc; ++c) {
    const Geo G = geo(c, T);
    KRow* kn_t = (!KC && !Q8 && (c & 1)) ? reinterpret_cast<KRow*>(sm.kx) : sm.k;
    wait_group<1>();  // KV, TM of chunk c (QM may still fly)
    __syncthreads();

    // ---- step scalars (warps 0, 1), q-token gates (warp 2); cumsums by warp scans
    if (tid < BT) {
      const int s = G.s0 + tid, t = s / NH, j = s - NH * t;
      const bool valid = t < T;
      float beta = 0.f, gr = 0.f;
      if (valid) {
        const long long ei = (bos + t) * p.sb + h * NH + j;
        const float b = word_val(sm.blw[tid], p.bl, ei, p.bl_f32);
        beta = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-b)));
        if (j == 0) {
          const long long di = (bos + t) * p.sd + h;
          gr = gate(word_val(sm.dcw[t - G.ta], p.dec, di, p.dec_f32), a_log, dt_bias, p.lb, p.has_lb);
        }
      }
      float x = gr;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x = __fadd_rn(x, y);
      }
      sm.beta[tid] = beta;
      sm.gst[tid] = x;  // warp-local inclusive sum
      if (lane == 31) sm.tot[warp] = x;
    } else if (tid < BT + 32) {
      const int r = lane, tq = G.ta + r;
      const bool fq = r < G.nq && tq * NH >= G.s0;
      float gr = 0.f;
      if (fq) {
        const long long di = (bos + tq) * p.sd + h;
        gr = gate(word_val(sm.dcw[r], p.dec, di, p.dec_f32), a_log, dt_bias, p.lb, p.has_lb);
      }
      float x = gr;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x = __fadd_rn(x, y);
      }
      sm.gq[r] = x;
      sm.egq[r] = texp(x);
    }
    __syncthreads();
    if (tid < BT) {
      const float gv = tid >= 32 ? __fadd_rn(sm.gst[tid], sm.tot[0]) : sm.gst[tid];
      sm.gd[tid] = gv;
      sm.eg[tid] = texp(gv);
    }
    __syncthreads();
    const float g_last = sm.gd[BT - 1];

    // ---- kn / kb (KC: conv of the raw rows here), vb = conv(v) beta
    if (KC) {
      if (warp < NH) {
        // sub-head j = warp; lane: columns 8 (lane & 15) .., tokens ta + 11 (lane >> 4) + 0 .. 10
        const int j = warp, kk0 = 8 * (lane & 15), r0 = 11 * (lane >> 4);
        float w[8][4];
        ldw8(w, p.wk, p.sw, static_cast<long long>(h) * (NH * KD) + j * KD + kk0);
        const __nv_bfloat16* xr = &sm.kx[j * KD + kk0];
        uint4 x0 = *reinterpret_cast<const uint4*>(xr + (r0 + 0) * KX_LD);
        uint4 x1 = *reinterpret_cast<const uint4*>(xr + (r0 + 1) * KX_LD);
        uint4 x2 = *reinterpret_cast<const uint4*>(xr + (r0 + 2) * KX_LD);
#pragma unroll 1
        for (int it = 0; it < 11; ++it) {
          const uint4 x3 = *reinterpret_cast<const uint4*>(xr + (r0 + it + 3) * KX_LD);
          const uint4 y = conv8x(x0, x1, x2, x3, w);
          float ss = sumsq8(y);
          ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
          ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
          ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
          ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 8));
          const int t = G.ta + r0 + it, rr = NH * t + j - G.s0;
          if (rr >= 0 && rr < BT) {
            uint4 kn = make_uint4(0u, 0u, 0u, 0u), kbv = kn;
            if (t < T) {
              kn = scale8(y, rsqrta(__fadd_rn(ss, p.eps)));
              kbv = scale8b(kn, sm.beta[rr], sm.eg[rr]);
            }
            *reinterpret_cast<uint4*>(&sm.k[rr][kk0]) = kn;
            *reinterpret_cast<uint4*>(&sm.kb[rr][kk0]) = kbv;
          }
          x0 = x1;
          x1 = x2;
          x2 = x3;
        }
      } else {
        // v conv: lane -> columns 8 (lane & 3) .., steps 8 (lane >> 2) .. + 7
        const int c0 = 8 * (lane & 3);
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
          const int r = 8 * (lane >> 2) + i, s = G.s0 + r, t = s / NH, j = s - NH * t;
          uint4 o = make_uint4(0u, 0u, 0u, 0u);
          if (t < T) {
            float w[8][4];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float4 f = *reinterpret_cast<const float4*>(&sm.wv[j][c0 + e][0]);
              w[e][0] = f.x; w[e][1] = f.y; w[e][2] = f.z; w[e][3] = f.w;
            }
            const int rv = t - G.ta;
            const uint4 y = conv8x(*reinterpret_cast<const uint4*>(&sm.vraw[rv][j * BV + c0]),
                                   *reinterpret_cast<const uint4*>(&sm.vraw[rv + 1][j * BV + c0]),
                                   *reinterpret_cast<const uint4*>(&sm.vraw[rv + 2][j * BV + c0]),
                                   *reinterpret_cast<const uint4*>(&sm.vraw[rv + 3][j * BV + c0]), w);
            o = scale8(y, sm.beta[r]);
          }
          *reinterpret_cast<uint4*>(&sm.vbx[r][c0]) = o;
        }
      }
    } else {
      if (Q8) {
        const int r = tid >> 1, half = tid & 1;
        const uint8_t* src = k8 + r * L8;
        cvt_q8<true>(src + 64 * half, *reinterpret_cast<const float*>(src + KD), &sm.k[r][64 * half], sm.beta[r],
                     sm.eg[r], &sm.kb[r][64 * half]);
      } else {
        const int r = tid >> 1, half = tid & 1;
        __nv_bfloat16* kr = &kn_t[r][64 * half];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 64; i += 8) ss = __fadd_rn(ss, sumsq8(*reinterpret_cast<const uint4*>(kr + i)));
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
        const float rs = rsqrta(__fadd_rn(ss, p.eps));
        const float be = sm.beta[r], ee = sm.eg[r];
        __nv_bfloat16* kbr = &sm.kb[r][64 * half];
#pragma unroll
        for (int i = 0; i < 64; i += 8) {
          const uint4 kn = scale8(*reinterpret_cast<const uint4*>(kr + i), rs);
          *reinterpret_cast<uint4*>(kr + i) = kn;
          *reinterpret_cast<uint4*>(kbr + i) = scale8b(kn, be, ee);
        }
      }
      {
        // v conv: step r = tid / 2, columns 16 (tid & 1) .. + 15 of this program's 32
        const int r = tid >> 1, s = G.s0 + r, t = s / NH, j = s - NH * t;
#pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
          const int c0 = 16 * (tid & 1) + 8 * hc;
          uint4 o = make_uint4(0u, 0u, 0u, 0u);
          if (Q8 && t < T) {
            o = scale8(*reinterpret_cast<const uint4*>(&sm.vraw[t - G.ta + 3][j * BV + c0]), sm.beta[r]);
          } else if (t < T) {
            float w[8][4];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float4 f = *reinterpret_cast<const float4*>(&sm.wv[j][c0 + e][0]);
              w[e][0] = f.x; w[e][1] = f.y; w[e][2] = f.z; w[e][3] = f.w;
            }
            const int rv = t - G.ta;
            const uint4 y = conv8x(*reinterpret_cast<const uint4*>(&sm.vraw[rv][j * BV + c0]),
                                   *reinterpret_cast<const uint4*>(&sm.vraw[rv + 1][j * BV + c0]),
                                   *reinterpret_cast<const uint4*>(&sm.vraw[rv + 2][j * BV + c0]),
                                   *reinterpret_cast<const uint4*>(&sm.vraw[rv + 3][j * BV + c0]), w);
            o = scale8(y, sm.beta[r]);
          }
          *reinterpret_cast<uint4*>(&sm.vbx[r][c0]) = o;
        }
      }
    }
    __syncthreads();
    load_kv(c + 1);  // raw k / v rows and words of chunk c consumed (post k: the other parity buffer)
    commit();

    // ---- w = T kb (16 n-tiles), u = T vb (4 n-tiles); rows 16 warp .. + 15, k blocks 0 .. warp
    float wacc[16][4], uacc[4][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) wacc[i][0] = wacc[i][1] = wacc[i][2] = wacc[i][3] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) uacc[i][0] = uacc[i][1] = uacc[i][2] = uacc[i][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (ks > warp) break;
      uint32_t a[4];
      ldsm4(a, &sm.tm[16 * warp + (lane & 15)][16 * ks + 8 * (lane >> 4)]);
      const int br = 16 * ks + (lane & 7) + 8 * ((lane >> 3) & 1), bc = 8 * (lane >> 4);
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t b[4];
        ldsm4t(b, &sm.kb[br][16 * np + bc]);
        mma(wacc[2 * np], a, b[0], b[1]);
        mma(wacc[2 * np + 1], a, b[2], b[3]);
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t b[4];
        ldsm4t(b, &sm.vbx[br][16 * np + bc]);
        mma(uacc[2 * np], a, b[0], b[1]);
        mma(uacc[2 * np + 1], a, b[2], b[3]);
      }
    }
    __syncthreads();  // T tile, kb and vb consumed by all warps
    load_t(c + 1);
    commit();

    // ---- vn = u - w S^T (w from the accumulators as A fragments), vnb (over vb) / vd (over kb)
    {
      float vacc[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) vacc[i][0] = vacc[i][1] = vacc[i][2] = vacc[i][3] = 0.f;
#pragma unroll
      for (int kc = 0; kc < 8; ++kc) {
        uint32_t a[4];
        a[0] = pack2(wacc[2 * kc][0], wacc[2 * kc][1]);
        a[1] = pack2(wacc[2 * kc][2], wacc[2 * kc][3]);
        a[2] = pack2(wacc[2 * kc + 1][0], wacc[2 * kc + 1][1]);
        a[3] = pack2(wacc[2 * kc + 1][2], wacc[2 * kc + 1][3]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          // B[k][n] = Sb[n][k]: rows n 16 np + (lane & 7) + 8 (lane >> 4), k 16 kc + 8 ((lane >> 3) & 1)
          uint32_t b[4];
          ldsm4(b, &sm.sb[16 * np + (lane & 7) + 8 * (lane >> 4)][16 * kc + 8 * ((lane >> 3) & 1)]);
          mma(vacc[2 * np], a, b[0], b[1]);
          mma(vacc[2 * np + 1], a, b[2], b[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = 16 * warp + g8 + 8 * hh, cc = 8 * nt + 2 * q4;
          const float u0 = __bfloat162float(__float2bfloat16(uacc[nt][2 * hh]));
          const float u1 = __bfloat162float(__float2bfloat16(uacc[nt][2 * hh + 1]));
          const float v0 = __fsub_rn(u0, vacc[nt][2 * hh]), v1 = __fsub_rn(u1, vacc[nt][2 * hh + 1]);
          const int s = G.s0 + r;
          const float f = (s / NH) < T ? texp(__fsub_rn(g_last, sm.gd[r])) : 0.f;
          *reinterpret_cast<uint32_t*>(&sm.vbx[r][cc]) = pack2(v0, v1);
          *reinterpret_cast<uint32_t*>(&vd[r][cc]) = pack2(__fmul_rn(v0, f), __fmul_rn(v1, f));
        }
    }
    wait_group<2>();  // QM of chunk c (KV / TM of chunk c + 1 may fly)
    __syncthreads();

    // ---- qn (QC: conv of the raw rows here, in place after a barrier)
    if (QC) {
      // lane: columns 8 (tid & 15) .., output rows 3 (tid >> 4) + 0 .. 2 (raw rows + 0 .. 5)
      const int kk0 = 8 * (tid & 15), r0 = 3 * (tid >> 4);
      float w[8][4];
      ldw8(w, p.wq, p.sw, static_cast<long long>(h) * KD + kk0);
      uint4 x[6], res[3];
#pragma unroll
      for (int i = 0; i < 6; ++i) x[i] = *reinterpret_cast<const uint4*>(&sm.q[r0 + i][kk0]);
#pragma unroll
      for (int o = 0; o < 3; ++o) {
        const uint4 y = conv8x(x[o], x[o + 1], x[o + 2], x[o + 3], w);
        float ss = sumsq8(y);
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 8));
        res[o] = scale8(y, rsqrta(__fadd_rn(ss, p.eps)));
      }
      __syncthreads();
#pragma unroll
      for (int o = 0; o < 3; ++o) *reinterpret_cast<uint4*>(&sm.q[r0 + o][kk0]) = res[o];
    } else if (Q8) {
      const int r = tid >> 1, half = tid & 1;
      const uint8_t* src = sq8 + r * L8;
      if (r < QR)
        cvt_q8<false>(src + 64 * half, *reinterpret_cast<const float*>(src + KD), &sm.q[r][64 * half], 0.f, 0.f, nullptr);
    } else if (tid < 64) {  // q norms: 2 threads per row (whole warps for the shuffle; rows >= QR idle)
      const int r = min(tid >> 1, QR - 1), half = tid & 1;
      __nv_bfloat16* qr = &sm.q[r][64 * half];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 64; i += 8) ss = __fadd_rn(ss, sumsq8(*reinterpret_cast<const uint4*>(qr + i)));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
      const float rs = rsqrta(__fadd_rn(ss, p.eps));
      if ((tid >> 1) < QR) {
#pragma unroll
        for (int i = 0; i < 64; i += 8)
          *reinterpret_cast<uint4*>(qr + i) = scale8(*reinterpret_cast<const uint4*>(qr + i), rs);
      }
    }
    __syncthreads();

    // ---- o = (qn S^T) exp(gq) scale + (M vnb) scale: warp -> m-tile warp & 1, v cols 16 (warp >> 1) .. + 15
    {
      const int mt = warp & 1, nh = warp >> 1;
      float oacc[2][4], macc[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        oacc[i][0] = oacc[i][1] = oacc[i][2] = oacc[i][3] = 0.f;
        macc[i][0] = macc[i][1] = macc[i][2] = macc[i][3] = 0.f;
      }
      const int ar = 16 * mt + (lane & 15);
#pragma unroll
      for (int kc = 0; kc < 8; ++kc) {
        uint32_t a[4], b[4];
        ldsm4(a, ar < QR ? &sm.q[ar][16 * kc + 8 * (lane >> 4)] : &sm.zero[8 * (lane >> 4)]);
        ldsm4(b, &sm.sb[16 * nh + (lane & 7) + 8 * (lane >> 4)][16 * kc + 8 * ((lane >> 3) & 1)]);
        mma(oacc[0], a, b[0], b[1]);
        mma(oacc[1], a, b[2], b[3]);
      }
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t a[4], b[4];
        ldsm4(a, ar < QR ? &sm.mq[ar][16 * kc + 8 * (lane >> 4)] : &sm.zero[8 * (lane >> 4)]);
        ldsm4t(b, &sm.vbx[16 * kc + (lane & 7) + 8 * ((lane >> 3) & 1)][16 * nh + 8 * (lane >> 4)]);
        mma(macc[0], a, b[0], b[1]);
        mma(macc[1], a, b[2], b[3]);
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = 16 * mt + g8 + 8 * hh;
          if (r < G.nq) {
            const float e = sm.egq[r];
            const float o0 = __fmaf_rn(__fmul_rn(oacc[nt][2 * hh], e), p.scale, __fmul_rn(macc[nt][2 * hh], p.scale));
            const float o1 = __fmaf_rn(__fmul_rn(oacc[nt][2 * hh + 1], e), p.scale, __fmul_rn(macc[nt][2 * hh + 1], p.scale));
            const int vv = BV * iv + 16 * nh + 8 * nt + 2 * q4;
            *reinterpret_cast<uint32_t*>(p.out + (bos + G.ta + r) * p.so + h * VD + vv) = pack2(o0, o1);
          }
        }
    }
    __syncthreads();  // q / M tiles and the old Sb consumed
    load_q(c + 1);
    commit();

    // ---- S = S exp(g_last) + (kn^T vd)^T: S^T rows k 32 warp + 16 mm .., cols v
    {
      float tacc[2][4][4];
#pragma unroll
      for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) tacc[mm][nt][0] = tacc[mm][nt][1] = tacc[mm][nt][2] = tacc[mm][nt][3] = 0.f;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t b[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np)
          ldsm4t(b[np], &vd[16 * kc + (lane & 7) + 8 * ((lane >> 3) & 1)][16 * np + 8 * (lane >> 4)]);
#pragma unroll
        for (int mm = 0; mm < 2; ++mm) {
          // A[k-row m][r] = kn[r][m]: matrices (m 0-7, r 0-7), (m 8-15, r 0-7), (m 0-7, r 8-15), (m 8-15, r 8-15)
          uint32_t a[4];
          ldsm4t(a, &kn_t[16 * kc + (lane & 7) + 8 * (lane >> 4)][32 * warp + 16 * mm + 8 * ((lane >> 3) & 1)]);
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            mma(tacc[mm][2 * np], a, b[np][0], b[np][1]);
            mma(tacc[mm][2 * np + 1], a, b[np][2], b[np][3]);
          }
        }
      }
      const float el = texp(g_last);
#pragma unroll
      for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) sacc[mm][nt][e] = __fmaf_rn(sacc[mm][nt][e], el, tacc[mm][nt][e]);
    }
    if (c == ckc) {
      float* cp = p.ckst + n * p.ck_row + h * p.ck_head;
#pragma unroll
      for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int kk = 32 * warp + 16 * mm + g8 + 8 * (e >> 1), vv = BV * iv + 8 * nt + 2 * q4 + (e & 1);
            cp[static_cast<long long>(vv) * KD + kk] = sacc[mm][nt][e];
          }
    }
    write_sb();  // old Sb readers are past the barrier above
  }
  wait_group<0>();
  {
    float* sp = p.st + row * p.st_row + h * p.st_head;
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kk = 32 * warp + 16 * mm + g8 + 8 * (e >> 1), vv = BV * iv + 8 * nt + 2 * q4 + (e & 1);
          sp[static_cast<long long>(vv) * KD + kk] = sacc[mm][nt][e];
        }
  }
}

template <bool KC, bool QC, bool Q8 = false>
int launch_t(const Prm& p, int N, cudaStream_t stream) {
  static bool attr = false;
  const int smem = static_cast<int>(sizeof(Smem));
  if (!attr) {
    if (cudaFuncSetAttribute(wyr_kernel<KC, QC, Q8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
      return 3;
    attr = true;
  }
  wyr_kernel<KC, QC, Q8><<<dim3(VD / BV, p.H, N), NT, smem, stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

}  // namespace

extern "C" {

int wyr_smem() { return static_cast<int>(sizeof(Smem)); }

// flags: 1 = KC (k conv here; k unused), 2 = QC (q conv here; q unused); q8 non-null: Q8
int wyr_launch(const void* q, long long sq, const void* k, long long sk, const void* xq, const void* xk, const void* xv,
               long long sx, const void* wq, const void* wk, const void* wv, long long sw, const void* cq,
               const void* cks, const void* cv, long long cs_row, long long cs_dim, long long cs_tok, const void* dec,
               long long sd, int dec_f32, const void* bl, long long sb, int bl_f32, const void* a_log,
               const void* dt_bias, float lb, int has_lb, float scale, float eps, void* out, long long so,
               const void* tsc, const void* msc, void* st, long long st_row, long long st_head, const void* sidx,
               const void* has, const void* cu, int N, const void* ck, void* ckst, long long ck_row, long long ck_head,
               int H, int flags, const void* q8, long long s8, long long q8s, void* stream) {
  Prm p;
  p.q = static_cast<const __nv_bfloat16*>(q); p.sq = sq;
  p.k = static_cast<const __nv_bfloat16*>(k); p.sk = sk;
  p.xq = static_cast<const __nv_bfloat16*>(xq); p.xk = static_cast<const __nv_bfloat16*>(xk);
  p.xv = static_cast<const __nv_bfloat16*>(xv); p.sx = sx;
  p.wq = static_cast<const __nv_bfloat16*>(wq); p.wk = static_cast<const __nv_bfloat16*>(wk);
  p.wv = static_cast<const __nv_bfloat16*>(wv); p.sw = sw;
  p.cq = static_cast<const __nv_bfloat16*>(cq); p.cks = static_cast<const __nv_bfloat16*>(cks);
  p.cv = static_cast<const __nv_bfloat16*>(cv); p.cs_row = cs_row; p.cs_dim = cs_dim; p.cs_tok = cs_tok;
  p.dec = dec; p.sd = sd; p.dec_f32 = dec_f32;
  p.bl = bl; p.sb = sb; p.bl_f32 = bl_f32;
  p.a_log = static_cast<const float*>(a_log); p.dt_bias = static_cast<const float*>(dt_bias);
  p.lb = lb; p.has_lb = has_lb; p.scale = scale; p.eps = eps;
  p.out = static_cast<__nv_bfloat16*>(out); p.so = so;
  p.tsc = static_cast<const __nv_bfloat16*>(tsc); p.msc = static_cast<const __nv_bfloat16*>(msc);
  p.st = static_cast<float*>(st); p.st_row = st_row; p.st_head = st_head;
  p.sidx = static_cast<const int*>(sidx); p.has = static_cast<const uint8_t*>(has); p.cu = static_cast<const int*>(cu);
  p.N = N;
  p.ck = static_cast<const int*>(ck); p.ckst = static_cast<float*>(ckst); p.ck_row = ck_row; p.ck_head = ck_head;
  p.H = H;
  p.q8 = static_cast<const uint8_t*>(q8); p.s8 = s8; p.q8s = q8s;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (q8 != nullptr) return launch_t<false, false, true>(p, N, s);
  switch (flags & 3) {
    case 0: return launch_t<false, false>(p, N, s);
    case 1: return launch_t<true, false>(p, N, s);
    case 2: return launch_t<false, true>(p, N, s);
    default: return launch_t<true, true>(p, N, s);
  }
}

}  // extern "C"
