// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// round 5: fused routed-expert prefill v6 (W13 -> clamped ReLU^2 -> W2) for NemoChonk.
//
// Same contract as fpf_kernels.cu (v5): one CTA = one moe_align block of BM = 32 slots of one expert, the
// [slots, 4096] intermediate never leaves the SM, out[slot, 768] = h W2^T in BF16 (then moe_fused_mul_sum).
// Changes against v5:
//   * chunk = 64 intermediate neurons (one Humming 64-n block); weights arrive by TMA tensor copies (one box per
//     piece + one for its scales; 1D bulk copies of the 512 B / 96 B rows were 3.7x slower: the TMA unit pays
//     per request) issued by a producer warp into a ring of 8 pieces (4 W1 k-quarters + 4 W2 column quarters),
//     with full / empty mbarriers, so loads run ahead of the 8 consumer warps without CTA-wide barriers;
//   * W1: x MXFP8 (e4m3 + E8M0 / 32) x W1 MXFP4, mma.sync kind::mxf8f6f4 m16n8k32 (as v5);
//   * h: MXFP4 (H4, e2m1 + E8M0 / 32) and W2 on the FP4-rate MMA (kind::mxf4nvf4 m16n8k64), or MXFP8 (!H4,
//     W2 as v5); the h scale rule is a template knob: ceil(log2(amax / 6)), floor(log2(amax)) - 2 (OCP, clips
//     to 6), or the one of the two with the smaller squared error over the 32 values (MSE);
//   * one consumer-wide barrier per chunk (h ready), a 2-warp barrier for the W1 K-half exchange.
// Round 9 (variant bit 16, CPA): the pieces are loaded by 2 producer warps with cp.async 16 B per lane and
// mbarrier completion (cp.async.mbarrier.arrive.noinc) instead of TMA tensor copies. On GB10 the TMA path
// saturates at ~22 GB/s per SM (1.07 TB/s over 48 SMs for any box shape and ring depth, kern/v7/tmabw.cu), while
// cp.async from 2 warps reaches ~2 TB/s (kern/v7/cpbw.cu); harness: 8192 tokens 10.45 -> 9.83 ms, 12288 tokens
// 13.70 -> 12.67 ms, same output bits. The L2 prefetch stays on the TMA unit (no SMEM traffic).
// Layout facts (probed on GB10, kern/mma_fmt.cu, kern/mma_fp4.cu): e2m1 operands of kind::mxf8f6f4 sit in bits
// [5:2] of 8-bit containers; kind::mxf4nvf4 m16n8k64 takes packed nibbles (low nibble = lower k), a0..a3 =
// (row g, k 8q..+7), (g + 8, same), (g, 32 + 8q..), (g + 8, same), b0 / b1 = (col g, k 8q..+7 / 32 + 8q..);
// scale_vec::2X uses bytes id, id + 1 of the scale register for the two k halves; scale lanes: B column n from
// lane 4 n, A row r from lane 4 r (r < 8) / 4 (r - 8) + 1.
// W1 (Humming): int32 [E][K/16][N/64][32 lanes][4]; nibble p of int jj of lane (g, q) in slice s, block b:
//   n = 64 b + 8 (2 jj + ((p >> 1) & 1)) + g, k = 16 s + 2 q + (p >> 2) + 8 (p & 1); scale uint8 [E][K/32][N],
//   within a 64-n block position 8 a + t holds n = 8 t + a.
// W2 (SPARSE_W2 k-major): uint8 [E][4096][384], byte j of row k: low nibble col j, high nibble col j + 384;
//   scale [E][4096/32][768].
// h k order inside a 32-k group (FP4): nibble i of lane q's word <-> k = 8 r + 2 q + o with
//   (r, o) = (0,0) (1,0) (0,1) (1,1) (2,0) (3,0) (2,1) (3,1) for i = 0..7; the W2 B fragment is built in the same
//   order from ldmatrix.trans registers (prmt + nibble merge).
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <map>
#include <tuple>

namespace {

constexpr int H = 768;
constexpr int I = 4096;
constexpr int BM = 32;
constexpr int NC = 64;
constexpr int NCH = I / NC;  // 64
constexpr int NWC = 8;       // consumer warps
constexpr int NPW = 2;  // producer warps (the TMA variant uses the first one only)
constexpr int NT = (NWC + NPW) * 32;
constexpr int XQ_LD = H + 16;
constexpr int NSLOT = 8;
constexpr int W1P = 12 * 512;     // 12 k16 slices x (32 lanes x 16 B) of one 64-n block
constexpr int W2_LD = 96;         // smem row stride of a W2 piece (TMA box, dense; 2-way ldmatrix conflicts)
constexpr int W2P = 64 * W2_LD;   // 6144
constexpr int SLOT = 6528;        // W1P + 384 = W2P + 384, multiple of 128
constexpr uint32_t PIECE_TX = 6528;
constexpr int HQ_LD = 80;

#ifdef FPF6_EXP_NOLOAD
#define FPF6_LOAD_W2 false
#else
#define FPF6_LOAD_W2 true
#endif
constexpr int W2_ROW = H / 2;     // 384 B

struct __align__(128) Smem {
  uint8_t ring[NSLOT][SLOT];        // 52224
  uint8_t xq[BM][XQ_LD];            // 25088
  float2 red[2][2][2][4][32];       // 8192  [mt][half][kh][n-tile][lane]
  uint8_t hq[2][BM][HQ_LD];         // 5120
  uint8_t hs[2][BM][2];             // 128
  uint8_t xs[BM][H / 32];           // 768
  int rows[BM];                     // 128
  unsigned long long full[NSLOT];   // 64
  unsigned long long empty[NSLOT];  // 64
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(unsigned long long* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(unsigned long long* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned long long* b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(b)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(unsigned long long* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, unsigned long long* b) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(b))
      : "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* m, int c0, int c1, int c2, unsigned long long* b) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
      ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(b))
      : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const CUtensorMap* m, int c0, int c1, unsigned long long* b) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
      ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(smem_u32(b))
      : "memory");
}
__device__ __forceinline__ void tma3_pf(const CUtensorMap* m, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];\n"
               ::"l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void tma2_pf(const CUtensorMap* m, int c0, int c1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];\n"
               ::"l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

// D += A(e4m3, 16x32) * B(e2m1 in 8-bit containers, 32x8), E8M0 scales (byte BIDA of sfa, byte BIDB of sfb)
template <int BIDB, int BIDA>
__device__ __forceinline__ void mma_mx8(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%13, 0}, {%11}, {%12, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BIDB), "n"(BIDA));
}
// D += A(e2m1 packed, 16x64) * B(e2m1 packed, 64x8), E8M0 scale_vec::2X (bytes BID, BID + 1)
template <int BIDB, int BIDA>
__device__ __forceinline__ void mma_mx4(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%13, 0}, {%11}, {%12, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BIDB), "n"(BIDA));
}

#define E2_LO(v) (((v) << 2) & 0x3C3C3C3Cu)
#define E2_HI(v) (((v) >> 2) & 0x3C3C3C3Cu)

// MXFP8 scale (as v5): E = ceil(log2(amax / 448)), E8M0 >= 28
__device__ __forceinline__ float mx_scale8(float amax, uint32_t& e8) {
  const uint32_t b = __float_as_uint(amax);
  const int eb = static_cast<int>(b >> 23) - 8 + ((b & 0x7FFFFFu) > 0x600000u ? 1 : 0);
  e8 = static_cast<uint32_t>(max(eb, 28));
  return __uint_as_float((254u - e8) << 23);
}
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %2, %1;\nmov.b16 %0, t;\n}\n" : "=h"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u32.u8 %0, t;\n}\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
// e2m1 code (sign bit ignored: h >= 0) -> value
__device__ __forceinline__ float e2m1_val(uint32_t c) {
  c &= 7u;
  return c < 2u ? 0.5f * static_cast<float>(c)
                : __uint_as_float(((c >> 1) + 126u) << 23) * (1.f + 0.5f * static_cast<float>(c & 1u));
}
__device__ __forceinline__ float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float relu2_bf16f(float gu_f32, float clamp, float inv_clamp) {
  float x = __bfloat162float(__float2bfloat16_rn(gu_f32));
  float c = __bfloat162float(__float2bfloat16_rn(clamp * tanh_approx(x * inv_clamp)));
  float r = (c != c) ? c : fmaxf(c, 0.f);
  return __bfloat162float(__float2bfloat16_rn(r * r));
}

// h (8 values of one row in one lane, 32-value group over the 4 lanes of a quad) -> MXFP4 word + E8M0
// HSC 0: E = ceil(log2(amax / 6)); 1: E = floor(log2(amax)) - 2 (values above 6 2^E clip to 6); 2: the one of
// {ceil, ceil - 1} with the smaller squared error over the group.
template <int HSC>
__device__ __forceinline__ uint32_t quant_h4(const float (&v)[4][2], float amax, uint32_t& e8out) {
  const uint32_t b = __float_as_uint(amax);
  const int ec = static_cast<int>(b >> 23) - 2 + ((b & 0x7FFFFFu) > 0x400000u ? 1 : 0);
  int e8 = HSC == 1 ? static_cast<int>(b >> 23) - 2 : ec;
  e8 = max(e8, 28);
  auto pack = [&](float inv) {
    return e2m1x2(v[0][0] * inv, v[1][0] * inv) | (e2m1x2(v[0][1] * inv, v[1][1] * inv) << 8) |
           (e2m1x2(v[2][0] * inv, v[3][0] * inv) << 16) | (e2m1x2(v[2][1] * inv, v[3][1] * inv) << 24);
  };
  if constexpr (HSC == 2) {
    const int e8b = max(e8 - 1, 28);
    const float inva = __uint_as_float(static_cast<uint32_t>(254 - e8) << 23);
    const float invb = __uint_as_float(static_cast<uint32_t>(254 - e8b) << 23);
    const uint32_t wa = pack(inva), wb = pack(invb);
    const float sa = __uint_as_float(static_cast<uint32_t>(e8) << 23);   // 2^(e8 - 127)
    const float sb = __uint_as_float(static_cast<uint32_t>(e8b) << 23);
    // nibble i <-> value index: (0,0) (1,0) (0,1) (1,1) (2,0) (3,0) (2,1) (3,1)
    const float vv[8] = {v[0][0], v[1][0], v[0][1], v[1][1], v[2][0], v[3][0], v[2][1], v[3][1]};
    float ea = 0.f, eb = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float da = vv[i] - e2m1_val(wa >> (4 * i)) * sa;
      const float db = vv[i] - e2m1_val(wb >> (4 * i)) * sb;
      ea = fmaf(da, da, ea);
      eb = fmaf(db, db, eb);
    }
    ea += __shfl_xor_sync(0xffffffffu, ea, 1);
    eb += __shfl_xor_sync(0xffffffffu, eb, 1);
    ea += __shfl_xor_sync(0xffffffffu, ea, 2);
    eb += __shfl_xor_sync(0xffffffffu, eb, 2);
    const bool useb = eb < ea;
    e8out = static_cast<uint32_t>(useb ? e8b : e8);
    return useb ? wb : wa;
  } else {
    e8out = static_cast<uint32_t>(e8);
    return pack(__uint_as_float(static_cast<uint32_t>(254 - e8) << 23));
  }
}

// Packed W2 scales: two bytes hold the low 4 bits of the scale bytes of columns j, j + 1 (low nibbles) and
// j + 384, j + 385 (high nibbles); every scale byte is 0x70 | nibble. Returns the four bytes in that order.
__device__ __forceinline__ uint32_t unpack_s2(uint32_t v) {
  return (v & 0x0F0Fu) | ((v & 0xF0F0u) << 12) | 0x70707070u;
}

template <bool H4, int HSC, bool CPA>
__global__ void __launch_bounds__(NT, 1)
    fpf6_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int topk, const int* __restrict__ sorted_ids,
                const int* __restrict__ expert_ids, const int* __restrict__ ntp,
                const __grid_constant__ CUtensorMap tw1, const __grid_constant__ CUtensorMap ts1,
                const __grid_constant__ CUtensorMap tw2, const __grid_constant__ CUtensorMap ts2,
                __nv_bfloat16* __restrict__ out, int ldo, int S, float clamp, float inv_clamp, int pf,
                const uint8_t* __restrict__ gw1, const uint8_t* __restrict__ gs1, const uint8_t* __restrict__ gw2,
                const uint8_t* __restrict__ gs2, int packed) {
  extern __shared__ __align__(128) uint8_t smem_buf[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_buf);
  const int blk = blockIdx.x;
  if (blk * BM >= __ldg(ntp)) return;
  const int e = __ldg(expert_ids + blk);
  if (e < 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  if (tid < BM) sm.rows[tid] = __ldg(sorted_ids + blk * BM + tid);
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NSLOT; ++i) {
      mbar_init(&sm.full[i], CPA ? 32 : 1);  // CPA: one cp.async.mbarrier.arrive.noinc per producer lane
      mbar_init(&sm.empty[i], i < 4 ? 4 : 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (CPA && warp >= NWC) {
    // ---- CPA producers: warp NWC + pw loads pieces idx = pw, pw + NPW, .. of every chunk (cp.async 16 B per lane)
    const int pw = warp - NWC;
    const bool pf_lead = pf > 0 && (blk == 0 || __ldg(expert_ids + blk - 1) != e);
    const uint8_t* w1e = gw1 + static_cast<size_t>(e) * (48 * 32768);
    const uint8_t* s1e = gs1 + static_cast<size_t>(e) * (24 * 4096);
    const uint8_t* w2e = gw2 + static_cast<size_t>(e) * (static_cast<size_t>(I) * 384);
    const uint8_t* s2e = gs2 + static_cast<size_t>(e) * (packed ? 128 * 384 : 128 * 2 * 384);
    for (int c = 0; c < NCH; ++c) {
      const uint32_t par = (c & 1) ^ 1;
#pragma unroll 1
      for (int idx = pw; idx < NSLOT; idx += NPW) {
        mbar_wait(&sm.empty[idx], par);
        uint8_t* dst = sm.ring[idx];
        unsigned long long* fb = &sm.full[idx];
#ifdef FPF6_EXP_NOLOAD
        mbar_arrive(fb);
#else
        if (idx < 4) {  // W1 k-quarter: 12 slices x 512 B (stride 32 KB) + scales 6 x 64 B (stride 4 KB)
          const uint8_t* w = w1e + static_cast<size_t>(12 * idx) * 32768 + 512 * c + 16 * lane;
#pragma unroll
          for (int r = 0; r < 12; ++r) cp16(dst + 512 * r + 16 * lane, w + static_cast<size_t>(r) * 32768);
          if (lane < 24) {
            const int r = lane >> 2, sg = lane & 3;
            cp16(dst + W1P + 64 * r + 16 * sg, s1e + (6 * idx + r) * 4096 + 64 * c + 16 * sg);
          }
        } else if (FPF6_LOAD_W2) {  // W2 column quarter: 64 rows x 96 B (stride 384) + scales 4 x 96 B
          const int p = idx - 4;
          const uint8_t* w = w2e + static_cast<size_t>(64 * c) * 384 + 96 * p;
#pragma unroll
          for (int j = 0; j < 12; ++j) {
            const int t = 32 * j + lane, r = t / 6, sg = t - 6 * r;
            cp16(dst + 96 * r + 16 * sg, w + r * 384 + 16 * sg);
          }
          if (lane < (packed ? 12 : 24)) {
            const int rr = lane / 6, sg = lane - 6 * rr;
            cp16(dst + W2P + 96 * rr + 16 * sg, s2e + ((packed ? 2 : 4) * c + rr) * 384 + 96 * p + 16 * sg);
          }
        }
        cp_arrive_noinc(fb);
#endif
        if (lane == 0 && pf_lead && c + pf < NCH) {
          const int cp = c + pf;
          if (idx < 4) {
            tma3_pf(&tw1, 128 * cp, 12 * idx, e);
            tma3_pf(&ts1, 64 * cp, 6 * idx, e);
          } else {
            const int p = idx - 4;
            tma2_pf(&tw2, 96 * p, e * I + 64 * cp);
            tma3_pf(&ts2, 96 * p, 0, e * (I / 32) + 2 * cp);
          }
        }
      }
    }
    return;
  }
  if (warp > NWC) return;
  if (warp == NWC) {
    // ---- producer (one lane): per chunk, W1 k-quarters (pieces 0..3) then W2 column quarters (pieces 4..7)
    // only the expert's first block prefetches (later blocks of a busy expert would add redundant L2 requests)
    const bool pf_lead = pf > 0 && (blk == 0 || __ldg(expert_ids + blk - 1) != e);
    if (lane == 0) {
      for (int c = 0; c < NCH; ++c) {
        const uint32_t par = (c & 1) ^ 1;
#pragma unroll 1
        for (int idx = 0; idx < NSLOT; ++idx) {
          mbar_wait(&sm.empty[idx], par);
          uint8_t* dst = sm.ring[idx];
          unsigned long long* fb = &sm.full[idx];
#ifdef FPF6_EXP_NOLOAD
          mbar_arrive(fb);
          if (idx < 0) {
#else
          mbar_expect_tx(fb, packed && idx >= 4 ? PIECE_TX - 192 : PIECE_TX);
          if (idx < 4) {
#endif
            tma3(dst, &tw1, 128 * c, 12 * idx, e, fb);        // [12 slices][512 B]
            tma3(dst + W1P, &ts1, 64 * c, 6 * idx, e, fb);    // [6 groups][64 B]
          } else if (FPF6_LOAD_W2) {
            const int p = idx - 4;
            tma2(dst, &tw2, 96 * p, e * I + 64 * c, fb);      // [64 rows][96 B]
            tma3(dst + W2P, &ts2, 96 * p, 0, e * (I / 32) + 2 * c, fb);  // [2 groups][lo, hi][96 B], packed [2 groups][96 B]
          }
          // L2 prefetch of the same piece pf chunks ahead (DRAM misses become L2 hits for the ring loads)
          if (pf_lead && c + pf < NCH) {
            const int cp = c + pf;
            if (idx < 4) {
              tma3_pf(&tw1, 128 * cp, 12 * idx, e);
              tma3_pf(&ts1, 64 * cp, 6 * idx, e);
            } else {
              const int p = idx - 4;
              tma2_pf(&tw2, 96 * p, e * I + 64 * cp);
              tma3_pf(&ts2, 96 * p, 0, e * (I / 32) + 2 * cp);
            }
          }
        }
      }
    }
    return;
  }

  // ---- x -> MXFP8 (xq in v5's MMA k order, xs)
  for (int r = warp; r < BM; r += NWC) {
    const int slot = sm.rows[r];
    if (lane < H / 32) {
      float v[32];
      if (slot < S) {
        const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(slot / topk) * ldx + lane * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint4 u = __ldg(src + j);
          const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            v[j * 8 + 2 * i] = __uint_as_float(w[i] << 16);
            v[j * 8 + 2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = 0.f;
      }
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
      uint32_t e8;
      const float inv = mx_scale8(amax, e8);
      sm.xs[r][lane] = static_cast<uint8_t>(e8);
      uint32_t wd[8];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
          const int k0 = 16 * hh + 2 * qq;
          wd[hh * 4 + qq] = e4m3x2(v[k0] * inv, v[k0 + 1] * inv) | (e4m3x2(v[k0 + 8] * inv, v[k0 + 9] * inv) << 16);
        }
      uint4* dst = reinterpret_cast<uint4*>(&sm.xq[r][lane * 32]);
      dst[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
      dst[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
    }
  }
  bar_sync(1, NWC * 32);

  // W1 role: m-tile mt, 32-n half of the chunk, K half kh (k32 steps 12 kh .. 12 kh + 11 = pieces 2 kh, 2 kh + 1)
  const int mt = warp & 1, half = (warp >> 1) & 1, kh = warp >> 2;
  const uint8_t* xa = &sm.xq[mt * 16 + (lane & 15)][16 * (lane >> 4)];
  uint32_t sfa1[3];
  {
    const uint8_t* xsr = sm.xs[mt * 16 + g + 8 * (q & 1)];
#pragma unroll
    for (int i = 0; i < 3; ++i)
      sfa1[i] = xsr[12 * kh + 4 * i] | (xsr[12 * kh + 4 * i + 1] << 8) | (xsr[12 * kh + 4 * i + 2] << 16) |
                (xsr[12 * kh + 4 * i + 3] << 24);
  }
  const int hrow = 16 * mt + g + 8 * kh;  // the row this lane finalizes after the K-half exchange
  // W2 role: both m-tiles, column quarter p2 (piece 4 + p2), col groups cc' = 3 sub .. 3 sub + 2 of the quarter
  const int p2 = warp >> 1, sub = warp & 1;
  float acc[2][3][4][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int b = 0; b < 3; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[m][b][c][i] = 0.f;

#pragma unroll 1
  for (int c = 0; c < NCH; ++c) {
    const uint32_t par = c & 1;
    // ---- W1(c): d[t] = x[rows of mt] . W1[n = 64 c + 32 half + 8 t + col, K half kh]
    float d[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) d[t][0] = d[t][1] = d[t][2] = d[t][3] = 0.f;
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const int idx = 2 * kh + pp;
      mbar_wait(&sm.full[idx], par);
      const uint8_t* piece = sm.ring[idx];
#ifndef FPF6_EXP_NOCOMP
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const int s = 12 * kh + 6 * pp + j;
        const int jl = 6 * pp + j;  // 0..11 within this warp's K half
        uint32_t af[4];
        ldsm_x4(af, xa + 32 * s);
        const uint2 v0 = *reinterpret_cast<const uint2*>(piece + (2 * j) * 512 + lane * 16 + 8 * half);
        const uint2 v1 = *reinterpret_cast<const uint2*>(piece + (2 * j + 1) * 512 + lane * 16 + 8 * half);
        const uint32_t sfb = *reinterpret_cast<const uint32_t*>(piece + W1P + j * 64 + 8 * g + 4 * half);
        const uint32_t sfa = sfa1[jl >> 2];
        {
          const uint32_t l0 = E2_LO(v0.x), h0 = E2_HI(v0.x), l1 = E2_LO(v1.x), h1 = E2_HI(v1.x);
          switch (jl & 3) {
#define FPF6_W1M(BA)                                                                              \
  case BA:                                                                                         \
    mma_mx8<0, BA>(d[0], af, prmt(l0, h0, 0x6420u), prmt(l1, h1, 0x6420u), sfa, sfb);              \
    mma_mx8<1, BA>(d[1], af, prmt(l0, h0, 0x7531u), prmt(l1, h1, 0x7531u), sfa, sfb);              \
    break;
            FPF6_W1M(0) FPF6_W1M(1) FPF6_W1M(2) FPF6_W1M(3)
#undef FPF6_W1M
          }
        }
        {
          const uint32_t l0 = E2_LO(v0.y), h0 = E2_HI(v0.y), l1 = E2_LO(v1.y), h1 = E2_HI(v1.y);
          switch (jl & 3) {
#define FPF6_W1M(BA)                                                                              \
  case BA:                                                                                         \
    mma_mx8<2, BA>(d[2], af, prmt(l0, h0, 0x6420u), prmt(l1, h1, 0x6420u), sfa, sfb);              \
    mma_mx8<3, BA>(d[3], af, prmt(l0, h0, 0x7531u), prmt(l1, h1, 0x7531u), sfa, sfb);              \
    break;
            FPF6_W1M(0) FPF6_W1M(1) FPF6_W1M(2) FPF6_W1M(3)
#undef FPF6_W1M
          }
        }
      }
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.empty[idx]);
    }

    // ---- K-half exchange: kh 0 keeps row g, kh 1 row g + 8 of the m-tile
#pragma unroll
    for (int t = 0; t < 4; ++t)
      sm.red[mt][half][kh][t][lane] = kh ? make_float2(d[t][0], d[t][1]) : make_float2(d[t][2], d[t][3]);
    bar_sync(2 + (warp & 3), 64);
    float hv[4][2];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const float2 o = sm.red[mt][half][kh ^ 1][t][lane];
      const float a0 = kh ? d[t][2] : d[t][0], a1 = kh ? d[t][3] : d[t][1];
      hv[t][0] = relu2_bf16f(a0 + o.x, clamp, inv_clamp);
      hv[t][1] = relu2_bf16f(a1 + o.y, clamp, inv_clamp);
    }
    // ---- quantize h(c): row hrow, k = 32 half + 8 t + 2 q + o (one 32-k group per quad)
    float m = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) m = fmaxf(m, fmaxf(hv[t][0], hv[t][1]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    uint32_t e8;
    if constexpr (H4) {
      const uint32_t w = quant_h4<HSC>(hv, m, e8);
      *reinterpret_cast<uint32_t*>(&sm.hq[c & 1][hrow][16 * half + 4 * q]) = w;
    } else {
      const float inv = mx_scale8(m, e8);
      // FP8 k order (v5): position 16 h' + 4 q + 2 a + b <-> k = 16 h' + 8 a + 2 q + b, here t = 2 h' + a
      uint8_t* hp = &sm.hq[c & 1][hrow][32 * half + 4 * q];
      *reinterpret_cast<uint32_t*>(hp) =
          e4m3x2(hv[0][0] * inv, hv[0][1] * inv) | (e4m3x2(hv[1][0] * inv, hv[1][1] * inv) << 16);
      *reinterpret_cast<uint32_t*>(hp + 16) =
          e4m3x2(hv[2][0] * inv, hv[2][1] * inv) | (e4m3x2(hv[3][0] * inv, hv[3][1] * inv) << 16);
    }
    if (q == 0) sm.hs[c & 1][hrow][half] = static_cast<uint8_t>(e8);
    bar_sync(1, NWC * 32);  // h(c) complete

    // ---- W2(c): out[rows, cols of this warp] += h(c) W2[64 c .. 64 c + 63, :]
    mbar_wait(&sm.full[4 + p2], par);
    {
      const uint8_t* piece = sm.ring[4 + p2];
      const uint8_t* s2p = piece + W2P;
      uint32_t sfa[2];
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
        const uint8_t* hsr = sm.hs[c & 1][16 * mm + g + 8 * (q & 1)];
        sfa[mm] = hsr[0] | (hsr[1] << 8);
      }
#ifdef FPF6_EXP_NOCOMP
      if (false) {
#else
      if constexpr (H4) {
#endif
        uint32_t af[2][4];
#pragma unroll
        for (int mm = 0; mm < 2; ++mm) ldsm_x4(af[mm], &sm.hq[c & 1][16 * mm + (lane & 15)][16 * (lane >> 4)]);
#pragma unroll
        for (int k3 = 0; k3 < 3; ++k3) {
          const int ccl = 3 * sub + k3;  // 16-byte column group within the quarter
          uint32_t R[8];
          ldsm_x4_t(R, piece + lane * W2_LD + ccl * 16);
          ldsm_x4_t(R + 4, piece + (32 + lane) * W2_LD + ccl * 16);
          uint32_t bel[2], beh[2], bol[2], boh[2];
#pragma unroll
          for (int G = 0; G < 2; ++G) {
            const uint32_t* r = R + 4 * G;
            const uint32_t pe = prmt(r[0], r[2], 0x6420u), qe = prmt(r[1], r[3], 0x6420u);
            const uint32_t po = prmt(r[0], r[2], 0x7531u), qo = prmt(r[1], r[3], 0x7531u);
            bel[G] = (pe & 0x0F0F0F0Fu) | ((qe << 4) & 0xF0F0F0F0u);
            beh[G] = ((pe >> 4) & 0x0F0F0F0Fu) | (qe & 0xF0F0F0F0u);
            bol[G] = (po & 0x0F0F0F0Fu) | ((qo << 4) & 0xF0F0F0F0u);
            boh[G] = ((po >> 4) & 0x0F0F0F0Fu) | (qo & 0xF0F0F0F0u);
          }
          const int cb = 16 * ccl + 2 * g;
          uint32_t s0, s1;  // bytes: lo col, lo col + 1, hi col, hi col + 1 of k32 group 0 / 1
          if (packed) {
            s0 = unpack_s2(*reinterpret_cast<const uint16_t*>(s2p + cb));
            s1 = unpack_s2(*reinterpret_cast<const uint16_t*>(s2p + 96 + cb));
          } else {
            s0 = *reinterpret_cast<const uint16_t*>(s2p + cb) |
                 (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(s2p + 96 + cb)) << 16);
            s1 = *reinterpret_cast<const uint16_t*>(s2p + 192 + cb) |
                 (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(s2p + 192 + 96 + cb)) << 16);
          }
          const uint32_t sfl = prmt(s0, s1, 0x5140u), sfh = prmt(s0, s1, 0x7362u);
#pragma unroll
          for (int mm = 0; mm < 2; ++mm) {
            mma_mx4<0, 0>(acc[mm][k3][0], af[mm], bel[0], bel[1], sfa[mm], sfl);  // col 16cc + 2g
            mma_mx4<2, 0>(acc[mm][k3][1], af[mm], bol[0], bol[1], sfa[mm], sfl);  // col 16cc + 2g + 1
            mma_mx4<0, 0>(acc[mm][k3][2], af[mm], beh[0], beh[1], sfa[mm], sfh);  // col 384 + 16cc + 2g
            mma_mx4<2, 0>(acc[mm][k3][3], af[mm], boh[0], boh[1], sfa[mm], sfh);  // col 384 + 16cc + 2g + 1
          }
        }
      } else if (!H4) {
#pragma unroll
        for (int G = 0; G < 2; ++G) {
          uint32_t af[2][4];
#pragma unroll
          for (int mm = 0; mm < 2; ++mm)
            ldsm_x4(af[mm], &sm.hq[c & 1][16 * mm + (lane & 15)][32 * G + 16 * (lane >> 4)]);
#pragma unroll
          for (int k3 = 0; k3 < 3; ++k3) {
            const int ccl = 3 * sub + k3;
            uint32_t r[4];
            ldsm_x4_t(r, piece + (32 * G + lane) * W2_LD + ccl * 16);
            const uint32_t ta = prmt(r[0], r[1], 0x6420u), tb = prmt(r[0], r[1], 0x7531u);
            const uint32_t tc = prmt(r[2], r[3], 0x6420u), td = prmt(r[2], r[3], 0x7531u);
            const int cb = 16 * ccl + 2 * g;
            const uint32_t sfb =
                packed ? unpack_s2(*reinterpret_cast<const uint16_t*>(s2p + G * 96 + cb))
                       : *reinterpret_cast<const uint16_t*>(s2p + G * 192 + cb) |
                             (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(s2p + G * 192 + 96 + cb)) << 16);
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
              if (G == 0) {
                mma_mx8<0, 0>(acc[mm][k3][0], af[mm], E2_LO(ta), E2_LO(tc), sfa[mm], sfb);
                mma_mx8<1, 0>(acc[mm][k3][1], af[mm], E2_LO(tb), E2_LO(td), sfa[mm], sfb);
                mma_mx8<2, 0>(acc[mm][k3][2], af[mm], E2_HI(ta), E2_HI(tc), sfa[mm], sfb);
                mma_mx8<3, 0>(acc[mm][k3][3], af[mm], E2_HI(tb), E2_HI(td), sfa[mm], sfb);
              } else {
                mma_mx8<0, 1>(acc[mm][k3][0], af[mm], E2_LO(ta), E2_LO(tc), sfa[mm], sfb);
                mma_mx8<1, 1>(acc[mm][k3][1], af[mm], E2_LO(tb), E2_LO(td), sfa[mm], sfb);
                mma_mx8<2, 1>(acc[mm][k3][2], af[mm], E2_HI(ta), E2_HI(tc), sfa[mm], sfb);
                mma_mx8<3, 1>(acc[mm][k3][3], af[mm], E2_HI(tb), E2_HI(td), sfa[mm], sfb);
              }
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.empty[4 + p2]);
    }
  }

  // ---- epilogue: cols (16 cc + 4 q + 0..3) and 384 + same, rows g / g + 8 of both m-tiles
#pragma unroll
  for (int mm = 0; mm < 2; ++mm) {
    const int s0 = sm.rows[16 * mm + g], s1 = sm.rows[16 * mm + g + 8];
#pragma unroll
    for (int k3 = 0; k3 < 3; ++k3) {
      const int col = 16 * (6 * p2 + 3 * sub + k3) + 4 * q;
      const float(*a)[4] = acc[mm][k3];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int sl = rh ? s1 : s0;
        if (sl >= S) continue;
        __nv_bfloat16* o = out + static_cast<size_t>(sl) * ldo;
        const __nv_bfloat162 lo0 = __floats2bfloat162_rn(a[0][2 * rh], a[1][2 * rh]);
        const __nv_bfloat162 lo1 = __floats2bfloat162_rn(a[0][2 * rh + 1], a[1][2 * rh + 1]);
        const __nv_bfloat162 hi0 = __floats2bfloat162_rn(a[2][2 * rh], a[3][2 * rh]);
        const __nv_bfloat162 hi1 = __floats2bfloat162_rn(a[2][2 * rh + 1], a[3][2 * rh + 1]);
        uint2 vl, vh;
        vl.x = *reinterpret_cast<const uint32_t*>(&lo0);
        vl.y = *reinterpret_cast<const uint32_t*>(&lo1);
        vh.x = *reinterpret_cast<const uint32_t*>(&hi0);
        vh.y = *reinterpret_cast<const uint32_t*>(&hi1);
        *reinterpret_cast<uint2*>(o + col) = vl;
        *reinterpret_cast<uint2*>(o + W2_ROW + col) = vh;
      }
    }
  }
}

struct Maps {
  CUtensorMap w1, s1, w2, s2;
};

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr) == cudaSuccess &&
        qr == cudaDriverEntryPointSuccess)
      fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// tensor maps per (W1, S1, W2, S2, E), built once per layer
const Maps* get_maps(const void* W1, const void* S1, const void* W2, const void* S2, int packed, int E) {
  static std::map<std::tuple<const void*, const void*, const void*, const void*, int, int>, Maps> cache;
  const auto key = std::make_tuple(W1, S1, W2, S2, packed, E);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  auto enc = encode_fn();
  if (enc == nullptr) return nullptr;
  Maps m;
  const cuuint32_t es[3] = {1, 1, 1};
  bool ok = true;
  {  // W1 int32 [E][48][64 blocks x 128 ints]
    const cuuint64_t dim[3] = {8192, 48, static_cast<cuuint64_t>(E)};
    const cuuint64_t str[2] = {32768, 32768ull * 48};
    const cuuint32_t box[3] = {128, 12, 1};
    ok &= enc(&m.w1, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, const_cast<void*>(W1), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  }
  {  // S1 uint8 [E][24][4096]
    const cuuint64_t dim[3] = {4096, 24, static_cast<cuuint64_t>(E)};
    const cuuint64_t str[2] = {4096, 4096ull * 24};
    const cuuint32_t box[3] = {64, 6, 1};
    ok &= enc(&m.s1, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(S1), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  }
  {  // W2 uint8 [E * 4096][384]
    const cuuint64_t dim[2] = {384, static_cast<cuuint64_t>(E) * 4096};
    const cuuint64_t str[1] = {384};
    const cuuint32_t box[2] = {96, 64};
    ok &= enc(&m.w2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(W2), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  }
  {  // S2 uint8 [E * 128 groups][2 halves][384], packed [E * 128 groups][1][384]
    const cuuint32_t halves = packed ? 1 : 2;
    const cuuint64_t dim[3] = {384, halves, static_cast<cuuint64_t>(E) * 128};
    const cuuint64_t str[2] = {384, 384 * halves};
    const cuuint32_t box[3] = {96, halves, 2};
    ok &= enc(&m.s2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(S2), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  }
  if (!ok) return nullptr;
  return &cache.emplace(key, m).first->second;
}

template <bool H4, int HSC, bool CPA>
int launch_t(const void* x, int ldx, int topk, const void* sid, const void* eid, const void* ntp, const Maps* mp,
             void* out, int ldo, int S, float clamp, int nblocks, int pf, cudaStream_t st, const void* W1,
             const void* S1, const void* W2, const void* S2, int packed) {
  static bool attr = false;
  const int smem = static_cast<int>(sizeof(Smem));
  if (!attr) {
    if (cudaFuncSetAttribute(fpf6_kernel<H4, HSC, CPA>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
      return 3;
    attr = true;
  }
  fpf6_kernel<H4, HSC, CPA><<<nblocks, NT, smem, st>>>(
      static_cast<const __nv_bfloat16*>(x), ldx, topk, static_cast<const int*>(sid), static_cast<const int*>(eid),
      static_cast<const int*>(ntp), mp->w1, mp->s1, mp->w2, mp->s2, static_cast<__nv_bfloat16*>(out), ldo, S,
      clamp, 1.f / clamp, pf, static_cast<const uint8_t*>(W1), static_cast<const uint8_t*>(S1),
      static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(S2), packed);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

}  // namespace

extern "C" {

int fpf6_version() { return 6; }
int fpf_abi() { return 2; }  // counts changes of the launch signature
int fpf6_bm() { return BM; }
int fpf6_smem() { return static_cast<int>(sizeof(Smem)); }

// variant & 0xff: 0 = h MXFP8 (W2 kind::mxf8f6f4), 1 = h MXFP4 ceil scale, 2 = h MXFP4 floor scale, 3 = h MXFP4 MSE
// variant >> 8 & 0xff: L2 prefetch distance in chunks (0 = off), issued by each expert's first block only
// variant >> 16 & 1: CPA (cp.async producer warps instead of the TMA producer)
int fpf6_launch(int variant, const void* x, int ldx, int topk, const void* sorted_ids, const void* expert_ids,
                const void* ntp, const void* W1, const void* S1, const void* W2, const void* S2, int packed, int E, void* out,
                int ldo, int S, float clamp, int nblocks, void* stream) {
  if (nblocks <= 0) return 0;
  if (ldx % 8 != 0 || ldo % 4 != 0) return 1;
  const Maps* mp = get_maps(W1, S1, W2, S2, packed, E);
  if (mp == nullptr) return 5;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int pf = (variant >> 8) & 0xff;
#define FPF6_CASES(CPA_)                                                                                              \
  switch (variant & 0xff) {                                                                                           \
    case 0: return launch_t<false, 0, CPA_>(x, ldx, topk, sorted_ids, expert_ids, ntp, mp, out, ldo, S, clamp, nblocks, pf, st, W1, S1, W2, S2, packed); \
    case 1: return launch_t<true, 0, CPA_>(x, ldx, topk, sorted_ids, expert_ids, ntp, mp, out, ldo, S, clamp, nblocks, pf, st, W1, S1, W2, S2, packed);  \
    case 2: return launch_t<true, 1, CPA_>(x, ldx, topk, sorted_ids, expert_ids, ntp, mp, out, ldo, S, clamp, nblocks, pf, st, W1, S1, W2, S2, packed);  \
    case 3: return launch_t<true, 2, CPA_>(x, ldx, topk, sorted_ids, expert_ids, ntp, mp, out, ldo, S, clamp, nblocks, pf, st, W1, S1, W2, S2, packed);  \
    default: return 2;                                                                                                \
  }
  if ((variant >> 16) & 1) {
    FPF6_CASES(true)
  } else {
    FPF6_CASES(false)
  }
#undef FPF6_CASES
}

}  // extern "C"
