// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Portions reproduce the computation order of DeepGEMM's sm120_fp8_mqa_logits kernel
// (MIT License, Copyright (c) 2025 DeepSeek); see LICENSES/MIT-DeepGEMM.txt.
// fidx_kernels.cu - fused DSA lightning-indexer prefill for sm_121a (round 7).
//
// Computes the ML5 indexer logits (4 real heads, FP8 q/k, fp32 weights and per-key scales) and selects the
// per-row top-k without writing the logits to memory:
//   H0   : logits -> per-row histogram of the fp16 high 11 bits (2048 bins, 16-bit counters in SMEM) -> threshold
//          bin b0, its fp32 order-key interval [dlo, dhi] and the count above it. Bins below the running threshold
//          of the partial histogram are not counted (the final threshold can only move up).
//   REF  : (rows whose threshold bin holds more than CAP keys, or whose 16-bit counters wrapped) radix levels of
//          <= 11 bits on (order key - dlo) restricted to [dlo, dhi], up to 3 levels (exact ties at the end).
//   EMIT : logits again -> keys above the threshold are written out, the threshold bin goes to a candidate list that
//          the same CTA reduces exactly (warp radix select on the fp32 order key).
// Single pass (fidx_topk1, round 8):
//   SMP  : logits of every S-th key only -> two bins per row: the floor (the r-th smallest sampled bin, r > topk / S)
//          and the sure bin (at most rsure < topk / S samples lie below it).
//   ONE  : logits of all keys once; keys below the sure bin are written out, the others whose bin is at or below the
//          floor go to a candidate list (fp32 order key + index), from which the CTA then selects the rest of the exact
//          top-k (warp radix select). That is right if at most topk keys lie below the sure bin and at least topk at or
//          below the floor; the other rows, and those whose list overflows, are flagged S_REDO and go through H0 / REF /
//          EMIT (gated launches that return at once when no row was flagged).
//          The lists belong to the CTAs that run at a time, not to the rows, so they stay in L2 instead of passing
//          through DRAM twice.
//
// Bit-exactness: the logit of every (query, key) is computed with the same operations in the same order as
// DeepGEMM's sm120_fp8_mqa_logits kernel (MIT license, (c) DeepSeek; vllm/third_party/deep_gemm/include/deep_gemm/
// impls/sm120_fp8_mqa_logits.cuh) on the 16/32-head zero-padded indexer: mma.sync m16n8k32 e4m3 with the standard
// fragment layout over 4 k-steps from zero, partial = 0 + fma(relu(d0), w0, relu(d1) * w1) (+0 for the padded n-tile),
// v = partial * key_scale, then the xor-1 / xor-2 shuffle sums (the padded lanes add +0). Two queries x 4 heads share
// one n-tile here, which leaves each column's dot product unchanged.
// Selection semantics follow vLLM's top_k_per_row_prefill (Apache-2.0, csrc/attention/dsa/topk/top_k_per_row.cu):
// the k largest logits by the fp32 order key, indices relative to the row start, unordered, -1 fill for short rows;
// exact ties at the cut-off are taken in an unspecified order (as there).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#ifndef FIDX_CV
#define FIDX_CV 0
#endif
#ifndef FIDX_EXP
#define FIDX_EXP 0
#endif
#ifndef FIDX_H0_NG
#define FIDX_H0_NG 4
#endif
#ifndef FIDX_EMIT_NG
#define FIDX_EMIT_NG 2
#endif
#ifndef FIDX_CAP
#define FIDX_CAP 1024
#endif
#ifndef FIDX_SMP_NG
#define FIDX_SMP_NG 4
#endif
#ifndef FIDX_ONE_NG
#define FIDX_ONE_NG 4
#endif
#ifndef FIDX_ONE_MINB
#define FIDX_ONE_MINB 2
#endif
#ifndef FIDX_ONE_NST
#define FIDX_ONE_NST 3
#endif

namespace fidx {

constexpr int H = 4, KVB = 64;
constexpr int CAP = FIDX_CAP;  // candidates per row in the EMIT pass
constexpr int STW = 8;         // ints of per-row state

// st[r*STW + i]: 0 status, 1 dlo, 2 dhi, 3 above, 4 prefix, 5 shift, 6 bin size, 7 level done
enum : int { S_ALL = -1, S_FIN = 1, S_REF = 2, S_DONE = 3, S_REDO = 4 };
enum : int { M_LOGITS = 0, M_H0 = 1, M_REF = 2, M_EMIT = 3, M_NONE = 4, M_SMP = 5, M_ONE = 6 };

struct Args {
  const uint8_t* q;      // [R, 4, 128] e4m3
  const float* w;        // [R, 4]
  const uint8_t* k;      // [Nk, 128] e4m3
  const float* ksc;      // [Nk]
  const int* ks;         // [R]
  const int* ke;         // [R]
  int R, Nk, topk, level;
  int* out; int out_stride;
  float* logits; long long lstride;
  int* st;               // [R, STW]
  uint32_t* cand;        // [R, CAP, 2]
  // single pass
  uint32_t* cand2;       // [lists, 2, BQ, capc]: fp32 order keys, then row-relative indices
  int* taken;            // [lists]: 1 while a CTA has the list
  int lists, capc, sstride, rsmp, rsure;
  int* redo;             // ONE: count of rows flagged S_REDO
  const int* gate;       // H0 / REF / EMIT: only rows flagged S_REDO, nothing at all when *gate == 0
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_fp8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// order key, smaller = larger logit (top_k_per_row's convention)
__device__ __forceinline__ uint32_t dkey(float x) {
  uint32_t b = __float_as_uint(x);
  return (b & 0x80000000u) ? b : (~b & 0x7fffffffu);
}
__device__ __forceinline__ float dval(uint32_t dk) {
  return __uint_as_float((dk & 0x80000000u) ? dk : (~dk & 0x7fffffffu));
}
__device__ __forceinline__ uint32_t bin0(float x) {
  uint32_t b = __half_as_ushort(__float2half(x));
  b = (b & 0x8000u) ? b : (~b & 0x7fffu);
  return b >> 5;
}
// smallest order key in [dkey(+inf), dkey(-inf)] whose fp16 bin is >= b (bin0 is monotone in the order key)
__device__ uint32_t bin_lower(uint32_t b) {
  uint32_t lo = 0x007fffffu, hi = 0xff800000u;  // dkey(+inf), dkey(-inf)
  if (bin0(dval(lo)) >= b) return lo;
  while (hi - lo > 1) {  // invariant: bin0(lo) < b <= bin0(hi)
    const uint32_t mid = lo + (hi - lo) / 2;
    if (bin0(dval(mid)) >= b) hi = mid; else lo = mid;
  }
  return hi;
}

template <int CV>
__device__ __forceinline__ float combine(float d0, float d1, float w0, float w1) {
  const float r0 = fmaxf(d0, 0.0f), r1 = fmaxf(d1, 0.0f);
  if constexpr (CV == 0) return __fmaf_rn(r0, w0, __fmul_rn(r1, w1));
  else if constexpr (CV == 1) return __fmaf_rn(r1, w1, __fmul_rn(r0, w0));
  else return __fadd_rn(__fmul_rn(r0, w0), __fmul_rn(r1, w1));
}

template <int BQ, int MODE, int NST>
struct Smem {
  static constexpr int Q = BQ * H * 128;
  static constexpr int W = BQ * H * 4;
  static constexpr int K = NST * KVB * 128;
  static constexpr int S = NST * KVB * 4;
  static constexpr int HIST = (MODE == M_H0 || MODE == M_SMP) ? BQ * 1024 * 4 : MODE == M_REF ? BQ * 2048 * 4 : 0;
  static constexpr int ROWS = BQ * 4 * 14;
  static constexpr int TOTAL = Q + W + K + S + HIST + ROWS + 16;
};

// warp-aggregated SMEM counter claim among the lanes of the same query (lanes with equal bit 1: t>>1)
__device__ __forceinline__ int claim(bool p, int* ctr, int lane) {
  const unsigned m = __ballot_sync(0xffffffffu, p);
  if (!m) return -1;
  const unsigned grp = m & ((lane & 2) ? 0xccccccccu : 0x33333333u);
  const int leader = grp ? __ffs(grp) - 1 : lane;
  int base = 0;
  if (p && lane == leader) base = atomicAdd(ctr, __popc(grp));
  base = __shfl_sync(0xffffffffu, base, leader);
  return p ? base + __popc(grp & ((1u << lane) - 1u)) : -1;
}

template <int BQ, int MODE, int CV, int NST, int NG>
__global__ void __launch_bounds__(128 * NG, MODE == M_ONE ? FIDX_ONE_MINB : 1) fidx_kernel(const Args a) {
  constexpr int NTHR = 128 * NG;  // 4 key groups x NG query groups of warps
  using SM = Smem<BQ, MODE, NST>;
  constexpr int NTW = BQ / (2 * NG);  // n-tiles per warp (2 queries per n-tile)
  static_assert(NTW >= 1 && (KVB * 8) % NTHR == 0, "tiling");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sQ = smem;
  float* sW = reinterpret_cast<float*>(smem + SM::Q);
  uint8_t* sK = smem + SM::Q + SM::W;
  float* sS = reinterpret_cast<float*>(smem + SM::Q + SM::W + SM::K);
  uint32_t* hist = reinterpret_cast<uint32_t*>(smem + SM::Q + SM::W + SM::K + SM::S);
  int* rows = reinterpret_cast<int*>(smem + SM::Q + SM::W + SM::K + SM::S + SM::HIST);
  int* sks = rows;              // [BQ]
  int* ske = rows + BQ;
  int* sact = rows + 2 * BQ;    // row takes part in this pass
  uint32_t* sdlo = reinterpret_cast<uint32_t*>(rows + 3 * BQ);
  uint32_t* sdhi = reinterpret_cast<uint32_t*>(rows + 4 * BQ);
  uint32_t* spfx = reinterpret_cast<uint32_t*>(rows + 5 * BQ);
  int* ssh = rows + 6 * BQ;     // shift
  int* sabv = rows + 7 * BQ;    // above
  int* ssel = rows + 8 * BQ;    // selected counter
  int* scnd = rows + 9 * BQ;    // candidate / tie counter
  int* sflr = rows + 10 * BQ;   // H0: bins above this are not counted
  int* sskp = rows + 11 * BQ;   // H0: skipped keys
  int* srange = rows + 12 * BQ; // [2]

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row0 = blockIdx.x * BQ;
  if constexpr (MODE == M_H0 || MODE == M_REF || MODE == M_EMIT)
    if (a.gate != nullptr && *reinterpret_cast<const volatile int*>(a.gate) == 0) return;

  if (tid < BQ) {
    const int r = row0 + tid;
    int act = 0, k0 = 0, k1 = 0, sh = 0, ab = 0, fl = 2047;
    uint32_t dlo = 0, dhi = 0, pf = 0;
    if (r < a.R) {
      k0 = a.ks[r]; k1 = a.ke[r];
      const int len = k1 - k0;
      if constexpr (MODE == M_LOGITS || MODE == M_NONE) act = len > 0;
      else if constexpr (MODE == M_H0) act = len > a.topk && (a.gate == nullptr || a.st[r * STW] == S_REDO);
      else if constexpr (MODE == M_SMP) act = len > a.capc;
      else if constexpr (MODE == M_ONE) { act = len > a.topk; fl = a.st[r * STW + 1]; dlo = (uint32_t)a.st[r * STW + 2]; }
      else {
        const int* st = a.st + r * STW;
        const int s = st[0];
        dlo = (uint32_t)st[1]; dhi = (uint32_t)st[2]; ab = st[3]; pf = (uint32_t)st[4]; sh = st[5];
        if constexpr (MODE == M_REF) act = s == S_REF && st[7] == a.level - 1;
        else act = s == S_FIN;
      }
    }
    sks[tid] = k0; ske[tid] = k1; sact[tid] = act; sdlo[tid] = dlo; sdhi[tid] = dhi; spfx[tid] = pf;
    ssh[tid] = sh; sabv[tid] = ab; ssel[tid] = 0; scnd[tid] = 0; sflr[tid] = fl; sskp[tid] = 0;
  }
  __syncthreads();
  if (tid == 0) {
    int lo = 0x7fffffff, hi = 0;
    for (int i = 0; i < BQ; ++i)
      if (sact[i]) { lo = min(lo, sks[i]); hi = max(hi, ske[i]); }
    srange[0] = lo; srange[1] = hi;
  }
  __syncthreads();
  const int kv_lo = srange[0], kv_hi = min(srange[1], a.Nk);
  const bool any = kv_lo < kv_hi;
  uint32_t* list = nullptr;  // ONE: this CTA's candidates, a free list from the SM's own ones on
  int li = 0;
  if constexpr (MODE == M_ONE) {
    __syncthreads();  // srange is read, thread 0 reuses it
    if (tid == 0) {
      uint32_t sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      li = (int)((sm * 2u) % (uint32_t)a.lists);
      while (atomicCAS(a.taken + li, 0, 1) != 0) li = li + 1 < a.lists ? li + 1 : 0;
      srange[0] = li;
    }
    __syncthreads();
    li = srange[0];
    list = a.cand2 + (size_t)li * 2 * BQ * a.capc;
  }

  if constexpr (MODE == M_REF)
    if (!any) return;

  if (any) {
    if constexpr (SM::HIST > 0) {
      for (int i = tid; i < SM::HIST / 4; i += NTHR) hist[i] = 0;
    }
    // Q tile [BQ*4 rows, 128 B] (16-B chunks xor-swizzled by row) + weights
    for (int i = tid; i < BQ * H * 8; i += NTHR) {
      const int rr = i >> 3, c = i & 7;
      const int qrow = row0 + (rr >> 2);
      const bool ok = qrow < a.R;
      cp16(sQ + rr * 128 + ((c ^ (rr & 7)) << 4), a.q + (size_t)(ok ? qrow : 0) * (H * 128) + (rr & 3) * 128 + c * 16, ok);
    }
    for (int i = tid; i < BQ * H; i += NTHR) {
      const int qrow = row0 + (i >> 2);
      const bool ok = qrow < a.R;
      cp4(sW + i, a.w + (size_t)(ok ? qrow : 0) * H + (i & 3), ok);
    }
    // SMP visits every sstride-th key of the range, the other modes all of it
    auto keyof = [&](int blk, int r) -> int {
      if constexpr (MODE == M_SMP) return kv_lo + (blk * KVB + r) * a.sstride;
      else return kv_lo + blk * KVB + r;
    };
    const int span = MODE == M_SMP ? KVB * a.sstride : KVB;
    const int nblk = (kv_hi - kv_lo + span - 1) / span;
    auto issue = [&](int blk) {
      if (blk < nblk) {
        const int st_ = blk % NST;
        uint8_t* dK = sK + st_ * (KVB * 128);
        #pragma unroll
        for (int j = 0; j < (KVB * 8) / NTHR; ++j) {
          const int i = tid + j * NTHR, rr = i >> 3, c = i & 7, key = keyof(blk, rr);
          const bool ok = key < a.Nk;
          cp16(dK + rr * 128 + ((c ^ (rr & 7)) << 4), a.k + (size_t)(ok ? key : 0) * 128 + c * 16, ok);
        }
        if (tid < KVB) {
          const int key = keyof(blk, tid);
          const bool ok = key < a.Nk;
          cp4(sS + st_ * KVB + tid, a.ksc + (ok ? key : 0), ok);
        }
      }
      cp_commit();
    };
    issue(0);           // group 0 also carries Q / weights
    #pragma unroll
    for (int s = 1; s < NST - 1; ++s) issue(s);

    const int g = lane >> 2, t = lane & 3;
    const int mt = warp & 3, ng = warp >> 2;
    uint32_t bq[NTW][4][2];
    float wr0[NTW], wr1[NTW];
    int qloc[NTW], rks[NTW], rke[NTW], rfl[NTW], rskip[NTW], rsh[NTW];
    uint32_t rdlo[NTW], rdhi[NTW], rpf[NTW];
    float acc = 0.f;

    for (int blk = 0; blk < nblk; ++blk) {
      cp_wait<NST - 2>();
      __syncthreads();
      if constexpr (MODE == M_H0) {
        // tighten the per-row floors from the partial histograms (all warps are past the previous stage)
        if (blk >= 32 && ((blk & (blk - 1)) == 0 || (blk & 511) == 0)) {
          for (int ql = warp; ql < BQ; ql += NTHR / 32) {
            if (!sact[ql]) continue;
            uint32_t local = 0;
            #pragma unroll 4
            for (int j = 0; j < 32; ++j) { const uint32_t w = hist[ql * 1024 + lane * 32 + j]; local += (w & 0xffffu) + (w >> 16); }
            uint32_t incl = local;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const uint32_t y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
            const uint32_t need = (uint32_t)a.topk;
            if (__shfl_sync(0xffffffffu, incl, 31) < need) continue;
            const uint32_t excl = incl - local;
            const unsigned m = __ballot_sync(0xffffffffu, excl < need && incl >= need);
            const int L = __ffs(m) - 1;
            int b = 0;
            if (lane == L) {
              uint32_t c = excl;
              for (int j = 0; j < 64; ++j) {
                const uint32_t w = hist[ql * 1024 + lane * 32 + (j >> 1)];
                const uint32_t n = (j & 1) ? (w >> 16) : (w & 0xffffu);
                if (c + n >= need) { b = lane * 64 + j; break; }
                c += n;
              }
              sflr[ql] = b;
            }
          }
          __syncthreads();
          #pragma unroll
          for (int i = 0; i < NTW; ++i) rfl[i] = sflr[qloc[i]];
        }
      }
      issue(blk + NST - 1);
      if (blk == 0) {
        #pragma unroll
        for (int i = 0; i < NTW; ++i) {
          const int nt = ng * NTW + i;
          const int brow = nt * 8 + (lane & 7);
          #pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const int c = ((lane >> 3) & 1) + 2 * kk;
            ldsm_x2(bq[i][kk][0], bq[i][kk][1], sQ + brow * 128 + ((c ^ (brow & 7)) << 4));
          }
          const int ql = nt * 2 + (t >> 1);
          qloc[i] = ql;
          const int h0 = (t & 1) * 2;
          wr0[i] = sW[ql * H + h0];
          wr1[i] = sW[ql * H + h0 + 1];
          rks[i] = sact[ql] ? sks[ql] : 0x7fffffff;
          rke[i] = sact[ql] ? ske[ql] : 0;
          rfl[i] = MODE == M_ONE ? sflr[ql] : 2047; rskip[i] = 0;
          rdlo[i] = sdlo[ql]; rdhi[i] = sdhi[ql]; rpf[i] = spfx[ql]; rsh[i] = ssh[ql];
        }
      }
      const int st_ = blk % NST;
      const uint8_t* cK = sK + st_ * (KVB * 128);
      uint32_t af[4][4];
      {
        const int arow = mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int c = (lane >> 4) + 2 * kk;
          ldsm_x4(af[kk], cK + arow * 128 + ((c ^ (arow & 7)) << 4));
        }
      }
      const float sc0 = sS[st_ * KVB + mt * 16 + g], sc1 = sS[st_ * KVB + mt * 16 + g + 8];
      const int key = keyof(blk, mt * 16 + g + ((t & 1) ? 8 : 0));
      float lg[NTW];
      bool vd[NTW];
      #pragma unroll
      for (int i = 0; i < NTW; ++i) {  // MMAs and logits of all n-tiles first (no branches)
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) mma_fp8(d, af[kk], bq[i][kk][0], bq[i][kk][1]);
        const float p0 = __fadd_rn(combine<CV>(d[0], d[1], wr0[i], wr1[i]), 0.0f);
        const float p1 = __fadd_rn(combine<CV>(d[2], d[3], wr0[i], wr1[i]), 0.0f);
        float v0 = __fmul_rn(p0, sc0), v1 = __fmul_rn(p1, sc1);
        v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 1));
        v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 1));
        lg[i] = __fadd_rn((t & 1) ? v1 : v0, 0.0f);
        vd[i] = key >= rks[i] && key < rke[i];
      }
      if constexpr (MODE == M_NONE) {
        #pragma unroll
        for (int i = 0; i < NTW; ++i) acc += vd[i] ? lg[i] : 0.f;
      } else if constexpr (MODE == M_LOGITS) {
        #pragma unroll
        for (int i = 0; i < NTW; ++i)
          if (vd[i]) a.logits[(size_t)(row0 + qloc[i]) * a.lstride + (key - rks[i])] = lg[i];
      } else if constexpr (MODE == M_H0 || MODE == M_SMP) {
        bool cn[NTW]; uint32_t bb[NTW]; bool anyc = false;
        #pragma unroll
        for (int i = 0; i < NTW; ++i) {
          bb[i] = bin0(lg[i]);
          cn[i] = vd[i] && (int)bb[i] <= rfl[i];
          rskip[i] += (vd[i] && !cn[i]) ? 1 : 0;
          anyc |= cn[i];
        }
        if (__any_sync(0xffffffffu, anyc)) {
          #pragma unroll
          for (int i = 0; i < NTW; ++i)
            if (cn[i]) atomicAdd(&hist[qloc[i] * 1024 + (bb[i] >> 1)], 1u << ((bb[i] & 1) * 16));
        }
      } else if constexpr (MODE == M_ONE) {
        bool cn[NTW], sr[NTW]; bool anyc = false;
        #pragma unroll
        for (int i = 0; i < NTW; ++i) {
          const int b = (int)bin0(lg[i]);
          sr[i] = vd[i] && b < (int)rdlo[i];
          cn[i] = vd[i] && !sr[i] && b <= rfl[i];
          anyc |= sr[i] | cn[i];
        }
        if (__any_sync(0xffffffffu, anyc)) {
          #pragma unroll
          for (int i = 0; i < NTW; ++i) {
            const int ql = qloc[i];
            const int ps = claim(sr[i], &ssel[ql], lane);
            if (sr[i] && ps < a.topk) a.out[(size_t)(row0 + ql) * a.out_stride + ps] = key - rks[i];
            const int pc = claim(cn[i], &scnd[ql], lane);
            if (cn[i] && pc < a.capc) {
              const size_t o = (size_t)ql * a.capc + pc;
              list[o] = dkey(lg[i]);
              list[(size_t)BQ * a.capc + o] = (uint32_t)(key - rks[i]);
            }
          }
        }
      } else if constexpr (MODE == M_REF) {
        #pragma unroll
        for (int i = 0; i < NTW; ++i) {
          const uint32_t dk = dkey(lg[i]);
          if (vd[i] && dk >= rdlo[i] && dk <= rdhi[i]) {
            const uint32_t rel = dk - rdlo[i];
            const int prev = rsh[i], ns = max(prev - 11, 0);
            if (prev >= 32 || (rel >> prev) == rpf[i])
              atomicAdd(&hist[qloc[i] * 2048 + ((rel >> ns) & ((1u << (prev - ns)) - 1u))], 1u);
          }
        }
      } else {  // M_EMIT
        bool sl[NTW], cd[NTW]; uint32_t dks[NTW]; bool anys = false;
        #pragma unroll
        for (int i = 0; i < NTW; ++i) {
          const uint32_t dk = dkey(lg[i]);
          dks[i] = dk;
          const uint32_t v = rsh[i] >= 32 ? 0u : ((dk - rdlo[i]) >> rsh[i]);
          sl[i] = vd[i] && (dk < rdlo[i] || (dk <= rdhi[i] && v < rpf[i]));
          cd[i] = vd[i] && dk >= rdlo[i] && dk <= rdhi[i] && v == rpf[i];
          anys |= sl[i] | cd[i];
        }
        if (__any_sync(0xffffffffu, anys)) {
          #pragma unroll
          for (int i = 0; i < NTW; ++i) {
            const int ql = qloc[i], row = row0 + ql;
            const int ps = claim(sl[i], &ssel[ql], lane);
            if (sl[i]) a.out[(size_t)row * a.out_stride + ps] = key - rks[i];
            const int pc = claim(cd[i], &scnd[ql], lane);
            if (cd[i]) {
              if (rsh[i] != 0) {
                if (pc < CAP) {
                  uint32_t* cp = a.cand + ((size_t)row * CAP + pc) * 2;
                  cp[0] = dks[i]; cp[1] = (uint32_t)(key - rks[i]);
                }
              } else if (pc < a.topk - sabv[ql]) {  // exact ties
                a.out[(size_t)row * a.out_stride + sabv[ql] + pc] = key - rks[i];
              }
            }
          }
        }
      }
    }
    cp_wait<0>();
    if (acc == 1.2345f) a.out[0] = (int)acc;
    if constexpr (MODE == M_H0) {
      if (nblk > 0) {
        #pragma unroll
        for (int i = 0; i < NTW; ++i) if (rskip[i]) atomicAdd(&sskp[qloc[i]], rskip[i]);
      }
    }
  }
  __syncthreads();

  // ---------------------------------------------------------------- per-row epilogues (one warp per row)
  if constexpr (MODE == M_H0 || MODE == M_REF) {
    for (int ql = warp; ql < BQ; ql += NTHR / 32) {
      const int row = row0 + ql;
      if (row >= a.R) continue;
      int* st = a.st + row * STW;
      if (!sact[ql]) {
        if (MODE == M_H0 && lane == 0 && a.gate == nullptr) st[0] = S_ALL;
        continue;
      }
      const int prev = MODE == M_H0 ? 0 : ssh[ql];
      const int ns = MODE == M_H0 ? 0 : max(prev - 11, 0);
      const int NB = MODE == M_H0 ? 2048 : (1 << (prev - ns));
      const int per = (NB + 31) / 32;
      auto cnt = [&](int b) -> uint32_t {
        if (b >= NB) return 0u;
        if constexpr (MODE == M_H0) {
          const uint32_t w = hist[ql * 1024 + (b >> 1)];
          return (b & 1) ? (w >> 16) : (w & 0xffffu);
        } else {
          return hist[ql * 2048 + b];
        }
      };
      uint32_t local = 0;
      for (int j = 0; j < per; ++j) local += cnt(lane * per + j);
      uint32_t incl = local;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
      }
      const uint32_t total = __shfl_sync(0xffffffffu, incl, 31);
      const int above_prev = MODE == M_H0 ? 0 : sabv[ql];
      const uint32_t need = (uint32_t)(a.topk - above_prev);
      if constexpr (MODE == M_H0) {
        if (total + (uint32_t)sskp[ql] != (uint32_t)(ske[ql] - sks[ql])) {  // a 16-bit counter wrapped: full refine
          if (lane == 0) {
            st[0] = S_REF; st[1] = 0; st[2] = (int)0xffffffffu; st[3] = 0; st[4] = 0; st[5] = 32;
            st[6] = ske[ql] - sks[ql]; st[7] = 0;
          }
          continue;
        }
      }
      const uint32_t excl = incl - local;
      const unsigned m = __ballot_sync(0xffffffffu, excl < need && incl >= need);
      const int L = __ffs(m) - 1;  // the lane holding the threshold bin (total >= need always)
      int bsel = 0; uint32_t before = 0, size = 0;
      if (lane == L) {
        uint32_t c = excl;
        for (int j = 0; j < per; ++j) {
          const uint32_t n = cnt(lane * per + j);
          if (c + n >= need) { bsel = lane * per + j; before = c; size = n; break; }
          c += n;
        }
        if constexpr (MODE == M_H0) {
          const uint32_t dlo = bin_lower((uint32_t)bsel);
          const uint32_t dhi = bsel >= 2047 ? 0xffffffffu : bin_lower((uint32_t)bsel + 1) - 1u;
          const uint32_t span = dhi - dlo;
          const int S = span == 0 ? 0 : 32 - __clz(span);
          st[0] = (size > (uint32_t)CAP && S > 0) ? S_REF : S_FIN; st[1] = (int)dlo; st[2] = (int)dhi; st[3] = (int)before;
          st[4] = 0; st[5] = S; st[6] = (int)size; st[7] = 0;
        } else {
          const uint32_t pf = (spfx[ql] << (prev - ns)) | (uint32_t)bsel;
          st[0] = (ns == 0 || size <= (uint32_t)CAP) ? S_FIN : S_REF;
          st[3] = above_prev + (int)before; st[4] = (int)pf; st[5] = ns; st[6] = (int)size; st[7] = a.level;
        }
      }
    }
  } else if constexpr (MODE == M_SMP) {
    for (int ql = warp; ql < BQ; ql += NTHR / 32) {
      const int row = row0 + ql;
      if (row >= a.R) continue;
      int* st = a.st + row * STW;
      if (!sact[ql]) { if (lane == 0) { st[1] = 2047; st[2] = 0; } continue; }
      uint32_t local = 0;
      #pragma unroll 4
      for (int j = 0; j < 32; ++j) { const uint32_t w = hist[ql * 1024 + lane * 32 + j]; local += (w & 0xffffu) + (w >> 16); }
      uint32_t incl = local;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const uint32_t y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
      const uint32_t excl = incl - local, total = __shfl_sync(0xffffffffu, incl, 31);
      #pragma unroll
      for (int e = 0; e < 2; ++e) {  // the first bin that brings the count to rsmp, the first that brings it above rsure
        const uint32_t need = (uint32_t)(e ? a.rsure + 1 : a.rsmp);
        if (total < need) { if (lane == 0) st[1 + e] = 2047; continue; }
        if (excl < need && incl >= need) {
          uint32_t c = excl;
          int b = 2047;
          for (int j = 0; j < 64; ++j) {
            const uint32_t w = hist[ql * 1024 + lane * 32 + (j >> 1)];
            const uint32_t n = (j & 1) ? (w >> 16) : (w & 0xffffu);
            if (c + n >= need) { b = lane * 64 + j; break; }
            c += n;
          }
          st[1 + e] = b;
        }
      }
    }
  } else if constexpr (MODE == M_ONE) {
    uint32_t* wh = reinterpret_cast<uint32_t*>(sK) + warp * 256;  // per-warp 256-bin scratch (K stages are free now)
    const unsigned lt = (1u << lane) - 1u;
    for (int ql = warp; ql < BQ; ql += NTHR / 32) {
      const int row = row0 + ql;
      if (row >= a.R) continue;
      int* orow = a.out + (size_t)row * a.out_stride;
      int* st = a.st + row * STW;
      const int len = ske[ql] - sks[ql];
      if (!sact[ql]) {  // row no longer than topk (or empty): all of it
        for (int j = lane; j < a.topk; j += 32) orow[j] = j < len ? j : -1;
        if (lane == 0) st[0] = S_DONE;
        continue;
      }
      const int c = scnd[ql], sure = ssel[ql];
      if (lane == 0) st[6] = c;
      if (sure > a.topk || sure + c < a.topk || c > a.capc) {  // H0 / REF / EMIT redo the row
        if (lane == 0) { st[0] = S_REDO; atomicAdd(a.redo, 1); }
        continue;
      }
      if (sure == a.topk) { if (lane == 0) st[0] = S_DONE; continue; }
      orow += sure;
      const int want = a.topk - sure;
      const uint32_t* ck = list + (size_t)ql * a.capc;     // order keys
      const uint32_t* ci = ck + (size_t)BQ * a.capc;       // indices
      constexpr int UB = 8;  // loads in flight per lane
      int need = want;
      uint32_t pfx = 0, msk = 0;
      #pragma unroll 1
      for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = lane; j < 256; j += 32) wh[j] = 0;
        __syncwarp();
        #pragma unroll 1
        for (int i0 = 0; i0 < c; i0 += 32 * UB) {
          uint32_t dk[UB];
          #pragma unroll
          for (int u = 0; u < UB; ++u) { const int i = i0 + u * 32 + lane; dk[u] = i < c ? ck[i] : 0u; }
          #pragma unroll
          for (int u = 0; u < UB; ++u) {
            const bool p = i0 + u * 32 + lane < c && (dk[u] & msk) == pfx;
            const uint32_t bn = (dk[u] >> shift) & 255u;
            const unsigned am = __ballot_sync(0xffffffffu, p);
            if (p) {
              const unsigned mm = __match_any_sync(am, bn);
              if (lane == __ffs(mm) - 1) atomicAdd(&wh[bn], (uint32_t)__popc(mm));
            }
          }
        }
        __syncwarp();
        uint32_t loc = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) loc += wh[lane * 8 + j];
        uint32_t incl = loc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const uint32_t y = __shfl_up_sync(0xffffffffu, incl, o);
          if (lane >= o) incl += y;
        }
        const uint32_t excl = incl - loc;
        const unsigned m = __ballot_sync(0xffffffffu, excl < (uint32_t)need && incl >= (uint32_t)need);
        const int L = __ffs(m) - 1;
        int b = 0; uint32_t before = 0;
        if (lane == L) {
          uint32_t cc = excl;
          for (int j = 0; j < 8; ++j) {
            const uint32_t n = wh[lane * 8 + j];
            if (cc + n >= (uint32_t)need) { b = lane * 8 + j; before = cc; break; }
            cc += n;
          }
        }
        b = __shfl_sync(0xffffffffu, b, L);
        before = __shfl_sync(0xffffffffu, before, L);
        need -= (int)before;
        pfx |= (uint32_t)b << shift;
        msk |= 255u << shift;
        __syncwarp();
      }
      // pfx = cut-off key T, need = ties at T to take; keys below T number want - need
      const int nlt = want - need;
      int bs = 0, bt = 0;
      #pragma unroll 1
      for (int i0 = 0; i0 < c; i0 += 32 * UB) {
        uint32_t dk[UB];
        #pragma unroll
        for (int u = 0; u < UB; ++u) { const int i = i0 + u * 32 + lane; dk[u] = i < c ? ck[i] : 0xffffffffu; }
        #pragma unroll
        for (int u = 0; u < UB; ++u) {
          const int i = i0 + u * 32 + lane;
          const bool sl = i < c && dk[u] < pfx, tie = i < c && dk[u] == pfx;
          const unsigned ms = __ballot_sync(0xffffffffu, sl), mt2 = __ballot_sync(0xffffffffu, tie);
          if (sl) orow[bs + __popc(ms & lt)] = (int)ci[i];
          if (tie) { const int r = bt + __popc(mt2 & lt); if (r < need) orow[nlt + r] = (int)ci[i]; }
          bs += __popc(ms); bt += __popc(mt2);
        }
      }
      if (lane == 0) st[0] = S_DONE;
    }
    __syncthreads();
    if (tid == 0) { __threadfence(); atomicExch(a.taken + li, 0); }
  } else if constexpr (MODE == M_EMIT) {
    uint32_t* wh = reinterpret_cast<uint32_t*>(sK) + warp * 256;  // per-warp 256-bin scratch (K stages are free now)
    const unsigned lt = (1u << lane) - 1u;
    for (int ql = warp; ql < BQ; ql += NTHR / 32) {
      const int row = row0 + ql;
      if (row >= a.R) continue;
      int* orow = a.out + (size_t)row * a.out_stride;
      const int len = ske[ql] - sks[ql];
      if (!sact[ql]) {  // S_ALL (or an empty row); gated: rows the single pass finished
        if (a.gate == nullptr)
          for (int j = lane; j < a.topk; j += 32) orow[j] = j < len ? j : -1;
        continue;
      }
      if (ssh[ql] == 0) continue;  // exact ties were written in the loop
      const int above = sabv[ql];
      const int c = min(scnd[ql], CAP);
      const uint32_t* cr = a.cand + (size_t)row * CAP * 2;
      int need = a.topk - above;
      uint32_t pfx = 0, msk = 0;
      #pragma unroll 1
      for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = lane; j < 256; j += 32) wh[j] = 0;
        __syncwarp();
        for (int i = lane; i < c; i += 32) {
          const uint32_t dk = cr[i * 2];
          if ((dk & msk) == pfx) atomicAdd(&wh[(dk >> shift) & 255], 1u);
        }
        __syncwarp();
        uint32_t loc = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) loc += wh[lane * 8 + j];
        uint32_t incl = loc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const uint32_t y = __shfl_up_sync(0xffffffffu, incl, o);
          if (lane >= o) incl += y;
        }
        const uint32_t excl = incl - loc;
        const unsigned m = __ballot_sync(0xffffffffu, excl < (uint32_t)need && incl >= (uint32_t)need);
        const int L = __ffs(m) - 1;
        int b = 0; uint32_t before = 0;
        if (lane == L) {
          uint32_t cc = excl;
          for (int j = 0; j < 8; ++j) {
            const uint32_t n = wh[lane * 8 + j];
            if (cc + n >= (uint32_t)need) { b = lane * 8 + j; before = cc; break; }
            cc += n;
          }
        }
        b = __shfl_sync(0xffffffffu, b, L);
        before = __shfl_sync(0xffffffffu, before, L);
        need -= (int)before;
        pfx |= (uint32_t)b << shift;
        msk |= 255u << shift;
        __syncwarp();
      }
      // pfx = cut-off key T, need = ties at T to take; candidates below T number (topk - above) - need
      const int nlt = a.topk - above - need;
      int bs = 0, bt = 0;
      for (int i0 = 0; i0 < c; i0 += 32) {
        const int i = i0 + lane;
        uint32_t dk = 0xffffffffu, ix = 0;
        if (i < c) { dk = cr[i * 2]; ix = cr[i * 2 + 1]; }
        const bool sl = i < c && dk < pfx, tie = i < c && dk == pfx;
        const unsigned ms = __ballot_sync(0xffffffffu, sl), mt2 = __ballot_sync(0xffffffffu, tie);
        if (sl) orow[above + bs + __popc(ms & lt)] = (int)ix;
        if (tie) { const int r = bt + __popc(mt2 & lt); if (r < need) orow[above + nlt + r] = (int)ix; }
        bs += __popc(ms); bt += __popc(mt2);
      }
    }
  }
}

template <int BQ, int MODE, int CV, int NST, int NG = 2>
static int launch(const Args& a, cudaStream_t s) {
  using SM = Smem<BQ, MODE, NST>;
  static_assert(SM::TOTAL <= 101376, "smem");
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(fidx_kernel<BQ, MODE, CV, NST, NG>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM::TOTAL) != cudaSuccess)
      return 1;
    init = true;
  }
  const int grid = (a.R + BQ - 1) / BQ;
  if (grid > 0) fidx_kernel<BQ, MODE, CV, NST, NG><<<grid, 128 * NG, SM::TOTAL, s>>>(a);
  return cudaGetLastError() != cudaSuccess ? 2 : 0;
}

static int num_sms() {
  static int n = 0;
  int dev = 0;
  if (!n && (cudaGetDevice(&dev) != cudaSuccess ||
             cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)) n = 128;
  return n;
}

}  // namespace fidx

using namespace fidx;

extern "C" {
int fidx_cap() { return CAP; }
int fidx_stw() { return STW; }

// logits in DeepGEMM's compressed layout (row r column j = key ks[r] + j), for exactness tests. cv: combine variant.
int fidx_logits(const void* q, const void* w, const void* k, const void* ksc, const void* ks, const void* ke, int R,
                int Nk, void* logits, long long lstride, int cv, void* stream) {
  Args a{};
  a.q = (const uint8_t*)q; a.w = (const float*)w; a.k = (const uint8_t*)k; a.ksc = (const float*)ksc;
  a.ks = (const int*)ks; a.ke = (const int*)ke; a.R = R; a.Nk = Nk; a.logits = (float*)logits; a.lstride = lstride;
  cudaStream_t s = (cudaStream_t)stream;
  if (cv == 0) return launch<16, M_LOGITS, 0, 3>(a, s);
  if (cv == 1) return launch<16, M_LOGITS, 1, 3>(a, s);
  if (cv == 2) return launch<16, M_LOGITS, 2, 3>(a, s);
  if (cv == 10) return launch<16, M_NONE, 0, 3>(a, s);
  if (cv == 11) return launch<16, M_NONE, 0, 4>(a, s);
  return 9;
}

// top-k: out [R, out_stride] int32 (row-relative indices, -1 fill); st [R, STW] int32; cand [R, CAP, 2] uint32
int fidx_topk(const void* q, const void* w, const void* k, const void* ksc, const void* ks, const void* ke, int R, int Nk,
              int topk, void* out, int out_stride, void* st, void* cand, void* stream) {
  Args a{};
  a.q = (const uint8_t*)q; a.w = (const float*)w; a.k = (const uint8_t*)k; a.ksc = (const float*)ksc;
  a.ks = (const int*)ks; a.ke = (const int*)ke; a.R = R; a.Nk = Nk; a.topk = topk;
  a.out = (int*)out; a.out_stride = out_stride; a.st = (int*)st; a.cand = (uint32_t*)cand;
  cudaStream_t s = (cudaStream_t)stream;
  int e = launch<16, M_H0, FIDX_CV, 3, FIDX_H0_NG>(a, s);
  for (int lv = 1; lv <= 3 && !e; ++lv) { a.level = lv; e = launch<8, M_REF, FIDX_CV, 3>(a, s); }
  if (!e) e = launch<16, M_EMIT, FIDX_CV, 3, FIDX_EMIT_NG>(a, s);
  return e;
}

// ints of fidx_topk1's scratch: candidate lists for all CTAs that can run at a time, their flags, the redo count
long long fidx_scratch_ints(int capc) {
  const long long lists = 2 * num_sms() + 16;
  return lists * (2ll * 16 * capc + 1) + 1;
}

// single pass: sample both bins (every sstride-th key, rsmp / rsure), one logits pass with an in-CTA exact select from its
// candidate list, then H0 / REF / EMIT for the rows it flagged (none normally). cand2: fidx_scratch_ints(capc) ints; the
// last one is the number of flagged rows.
int fidx_topk1(const void* q, const void* w, const void* k, const void* ksc, const void* ks, const void* ke, int R,
               int Nk, int topk, void* out, int out_stride, void* st, void* cand, void* cand2, int capc, int sstride,
               int rsmp, int rsure, void* stream) {
  if (capc < topk || sstride < 1 || rsmp < 1 || rsure < 0) return 8;
  Args a{};
  a.q = (const uint8_t*)q; a.w = (const float*)w; a.k = (const uint8_t*)k; a.ksc = (const float*)ksc;
  a.ks = (const int*)ks; a.ke = (const int*)ke; a.R = R; a.Nk = Nk; a.topk = topk;
  a.out = (int*)out; a.out_stride = out_stride; a.st = (int*)st; a.cand = (uint32_t*)cand;
  a.cand2 = (uint32_t*)cand2; a.capc = capc; a.sstride = sstride; a.rsmp = rsmp; a.rsure = rsure;
  a.lists = 2 * num_sms() + 16;
  a.taken = (int*)cand2 + a.lists * 2ll * 16 * capc;
  a.redo = a.taken + a.lists;
  cudaStream_t s = (cudaStream_t)stream;
  if (cudaMemsetAsync(a.taken, 0, sizeof(int) * (a.lists + 1), s) != cudaSuccess) return 7;
  int e = launch<16, M_SMP, FIDX_CV, 3, FIDX_SMP_NG>(a, s);
  if (!e) e = launch<16, M_ONE, FIDX_CV, FIDX_ONE_NST, FIDX_ONE_NG>(a, s);
  Args b = a;
  b.redo = nullptr; b.gate = a.redo;
  if (!e) e = launch<16, M_H0, FIDX_CV, 3, FIDX_H0_NG>(b, s);
  for (int lv = 1; lv <= 3 && !e; ++lv) { b.level = lv; e = launch<8, M_REF, FIDX_CV, 3>(b, s); }
  if (!e) e = launch<16, M_EMIT, FIDX_CV, 3, FIDX_EMIT_NG>(b, s);
  return e;
}
}
