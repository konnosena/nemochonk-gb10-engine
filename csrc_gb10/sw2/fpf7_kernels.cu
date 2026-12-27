// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Fused routed-expert prefill v7 (W13 -> clamped ReLU^2 -> W2 -> top-k weighted sum) for NemoChonk.
//
// Reads the same weights as v6 (fpf6_kernels.cu describes the layouts and the MMA register facts). Differences:
//   * x is quantized once per token by fpf7_xprep, not once per slot, to NVFP4: e2m1 with one ue4m3 scale per 16
//     values and one power-of-two factor per token. XT = 1: one term, scale chosen by squared error. XT = 2: a second
//     NVFP4 term holds the rounding error of the first; W1 runs over both (twice the MMAs of phase 1).
//   * h is NVFP4 too, so both GEMMs run at the FP4 rate (kind::mxf4nvf4, scale_vec::4X, ue4m3). The E8M0 weight
//     scales become ue4m3 powers of two: exact inside a 14-binade window below the layer's largest scale; groups
//     below it (< 2^-14 of the largest) count as zero.
//   * two phases per block: all of W1 first, then W2. The intermediate neurons that are zero for the whole block are
//     known before W2 starts and those W2 rows are never read (their h codes are 0 and e2m1 has no inf / nan, so
//     stale SMEM contents cannot leak into the result). h waits in a scratch slot per SM (144 KB, meant to stay in
//     L2).
//   * 16 warps that all run MMAs. The MMA unit and the ALUs of an SM partition share its issue slots, so every warp
//     covers all four 16-row tiles of the block: one preparation of the weight operand serves 16 MMAs. Phase 1: each
//     warp loads, multiplies and finishes (tanh, square, quantize) one 32-neuron half of every 8th chunk. Phase 2: 12
//     warps own one 16-byte column group each, 4 warps only load.
//   * BM = 64 slots per block. Phase 2 runs in two column halves, because 64 x 768 fp32 accumulators do not fit the
//     register file. Empty 16-row tiles are not computed.
//   * RED = 1 adds weight * out into [tokens, 768] with BF16 atomics (no [tokens * topk, 768] round trip and no second
//     pass; the summation order, so the last bit, varies between runs). RED = 0 writes the slots like v6
//     (deterministic, moe_fused_mul_sum follows).
// The k order inside a 32-k group is v6's: nibble i of lane q's word <-> k = 8 r + 2 q + o, (r, o) = (0,0) (1,0)
// (0,1) (1,1) (2,0) (3,0) (2,1) (3,1). A 16-value scale group of the MMA (lanes q = 0, 1 or q = 2, 3) is therefore
// { k : k mod 8 < 4 } or { k : k mod 8 >= 4 } of the 32-k group.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int H = 768;
constexpr int I = 4096;
constexpr int NC = 64;
constexpr int NCH = I / NC;  // 64 chunks of 64 intermediate neurons
constexpr int BM = 64;       // slots per block
constexpr int NW = 16, NT = NW * 32;
constexpr int NMW = 12;      // phase 2: MMA warps; the other 4 load
constexpr int SMEM_MAX = 101376;  // sm_12x limit per block
constexpr int MISC = 2432, ALL = (SMEM_MAX - MISC) & ~127;
// phase 1: per x term codes (row stride 400: conflict-free ldmatrix) and scales, then for each of NG chunk groups a
// ring of RP pieces = PS k-slices (512 B) + PS / 2 scale rows (64 B) of one chunk
constexpr int NG = 8;
constexpr int LDX = 400, XBYTES = (BM * (LDX + 48) + 127) & ~127;
constexpr int PS = 4, PPC = 48 / PS, P1 = PS * 512 + PS * 32;
template <int XT>
constexpr int RING1 = (ALL - XT * XBYTES) / (NG * P1);
constexpr int RP_MAX = RING1<1>;
// phase 2: two column passes (64 x 768 fp32 accumulators do not fit the register file); pieces = 64 rows x CB (row
// stride CB + 16) + 4 CB scales + [BM][32] h codes + [BM][4] h scales
constexpr int NP = 2, CB = 384 / NP, NCH2 = CB / 32;  // NCH2: 16-byte column groups per loading warp
constexpr int LD2 = CB + 16, PH = 64 * LD2 + 4 * CB, P2 = PH + BM * 36;
constexpr int RS = ALL / P2;
static_assert(RS >= 4 && NMW == CB / 16, "layout");

struct Misc {
  unsigned long long full1[NG * RP_MAX], empty1[NG * RP_MAX], full2[RS], empty2[RS], p1done;
  uint32_t live[NCH][2];  // [chunk][32-k half]
  int rows[BM];
  float rs[BM], tw[BM];
  int slot;
};
static_assert(sizeof(Misc) <= MISC, "Misc");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(unsigned long long* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count));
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
// SMEM address of a cp.async, in one general register. ptxas may fold a warp-uniform part of the address into the
// instruction ([R + UR + imm]); the GPU rejects that form (illegal instruction). A xor with a zero ptxas cannot see
// (Args::zero) stops the folding. p must contain the thread's own offset; add only compile-time constants to the
// result.
__device__ __forceinline__ uint32_t cp_addr(const void* p, uint32_t zero) { return smem_u32(p) ^ zero; }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16_if(bool cond, uint32_t dst, const void* src) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.s32 p, %2, 0;\n@p cp.async.cg.shared.global [%0], [%1], 16;\n}\n" ::"r"(
                   dst),
               "l"(src), "r"(static_cast<int>(cond))
               : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void cp_arrive_noinc(unsigned long long* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void pf_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ uint64_t evict_last() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t evict_normal() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void st(void* p, uint32_t v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(p), "r"(v), "l"(pol) : "memory");
}
__device__ __forceinline__ void st(void* p, uint16_t v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(p), "h"(v), "l"(pol) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint32_t redux_or(uint32_t v) {
  uint32_t r;
  asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;\n" : "=r"(r) : "r"(v));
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
// D += A(e2m1, 16x64) * B(e2m1, 64x8), four ue4m3 scales (one per 16 k) per row / column
__device__ __forceinline__ void mma_nv4(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// four E8M0 bytes -> ue4m3 powers of two with exponent field e8 - base, 0 for bytes below base; every byte is at most
// base + 15, off = 0x80 - base in each byte
__device__ __forceinline__ uint32_t mx2nv(uint32_t v, uint32_t off) {
  const uint32_t t = v + off;  // bit 7: e8 >= base
  return (t << 3) & prmt(t, 0u, 0xBA98u) & 0x78787878u;  // the selector replicates bit 7 of each byte
}
// a where m is set, else b
__device__ __forceinline__ uint32_t bitsel(uint32_t m, uint32_t a, uint32_t b) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xCA;\n" : "=r"(r) : "r"(m), "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u32.u8 %0, t;\n}\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float max3(float x, float y, float z) {
  float r;
  asm("max.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(x), "f"(y), "f"(z));
  return r;
}
// positive float -> nearest ue4m3 code in [2^-6, 448], and the value of a (normal) code
__device__ __forceinline__ uint32_t ue4m3_code(float s) {
  const int c = static_cast<int>((__float_as_uint(s) + (1u << 19)) >> 20) - 960;
  return static_cast<uint32_t>(min(max(c, 8), 126));
}
__device__ __forceinline__ float ue4m3_val(uint32_t c) { return __uint_as_float((c + 960u) << 20); }
__device__ __forceinline__ float exp2i(int e) { return __uint_as_float(static_cast<uint32_t>(e + 127) << 23); }

// ------------------------------------------------------------------ per-token x quantization
// one warp per token: lanes 0..23 own one 32-value group; every lane clears 3 x 16 B of the output row
__global__ void xprep_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int M, uint8_t* __restrict__ xq,
                             uint8_t* __restrict__ xs, float* __restrict__ rs, __nv_bfloat16* __restrict__ zero,
                             int ldz, int terms) {
  const int tok = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tok >= M) return;
  const uint64_t pol = evict_last();
  float v[32];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) v[i] = 0.f;
  if (lane < H / 32) {
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * ldx + lane * 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 u = src[j];
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[j * 8 + 2 * i] = __uint_as_float(w[i] << 16);
        v[j * 8 + 2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
  auto st16 = [&](void* p, uint4 u) {
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;\n" ::"l"(p), "r"(u.x), "r"(u.y), "r"(u.z),
                 "r"(u.w), "l"(pol)
                 : "memory");
  };
  float rmax = amax;
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, s));
  // token factor 2^er: the largest group scale lands in [128, 256) (ue4m3 tops out at 448)
  const uint32_t b = __float_as_uint(fmaxf(rmax * (1.f / 6.f), 1e-30f));
  const int er = min(max(static_cast<int>(b >> 23) - 127 - 7, -110), 110);
  const float ir = exp2i(-er);
  if (lane == 0) rs[tok] = exp2i(er);
  if (lane < H / 32) {
    for (int term = 0; term < terms; ++term) {
      uint32_t wd[4] = {0u, 0u, 0u, 0u}, sc = 0u;
#pragma unroll
      for (int G = 0; G < 2; ++G) {
        float y[16], gm = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          y[i] = v[8 * (i >> 2) + 4 * G + (i & 3)] * (term == 0 ? ir : 1.f);
          gm = fmaxf(gm, fabsf(y[i]));
        }
        // nearest e2m1 value of y / s, times s: step 0.5 below 2, 1 below 4, 2 above
        auto round = [](float y, float s, float is) {
          const float a = fminf(fabsf(y) * is, 6.f);
          const float st = a < 2.f ? 0.5f : (a < 4.f ? 1.f : 2.f);
          const float ist = a < 2.f ? 2.f : (a < 4.f ? 1.f : 0.5f);
          return rintf(a * ist) * st * s;
        };
        // scale: amax / 6; with a single term the best of the ue4m3 codes from about amax / 12 to amax / 5
        const int c0 = static_cast<int>(ue4m3_code(gm * (1.f / 6.f)));
        int best = c0;
        float be = 3.4e38f;
        for (int c = max(c0 - 8, 8); terms == 1 && c <= min(c0 + 2, 126); ++c) {
          const float s = ue4m3_val(c), is = rcp(s);
          float err = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const float d = fabsf(y[i]) - round(y[i], s, is);
            err += d * d;
          }
          if (err < be) {
            be = err;
            best = c;
          }
        }
        const float s = ue4m3_val(best), is = rcp(s);
        sc |= static_cast<uint32_t>(best) << (8 * G);
        // y index i = 4 r + (2 (q & 1) + o)
#pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
          const int o0 = 2 * qq, o1 = 2 * qq + 1;
          wd[2 * G + qq] = e2m1x2(y[o0] * is, y[4 + o0] * is) | (e2m1x2(y[o1] * is, y[4 + o1] * is) << 8) |
                           (e2m1x2(y[8 + o0] * is, y[12 + o0] * is) << 16) |
                           (e2m1x2(y[8 + o1] * is, y[12 + o1] * is) << 24);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) v[8 * (i >> 2) + 4 * G + (i & 3)] = y[i] - copysignf(round(y[i], s, is), y[i]);
      }
      const size_t row = static_cast<size_t>(tok) * terms + term;
      st16(xq + row * (H / 2) + 16 * lane, make_uint4(wd[0], wd[1], wd[2], wd[3]));
      reinterpret_cast<uint16_t*>(xs)[row * 24 + lane] = static_cast<uint16_t>(sc);
    }
  }
  if (zero != nullptr) {
    uint8_t* z = reinterpret_cast<uint8_t*>(zero + static_cast<size_t>(tok) * ldz) + 16 * lane;
#pragma unroll
    for (int j = 0; j < 3; ++j) st16(z + 512 * j, make_uint4(0u, 0u, 0u, 0u));
  }
}

// h of one block
struct HMem {
  uint8_t code[NCH][2][BM][16];  // [chunk][32-k half][row]
  uint8_t scale[NCH][BM][2][2];  // [chunk][row][32-k half]
};

struct Args {
  const uint8_t *xq, *xs;
  const float* rs;
  const int *sorted_ids, *expert_ids, *ntp;
  const uint8_t *w1, *s1, *w2, *s2;
  const float* tw;
  __nv_bfloat16* out;
  int* lock;              // [nslots] scratch slots in use
  uint8_t* scratch;       // [nslots] HMem
  int nslots, topk, ldo, S;
  uint32_t base1, base2;  // E8M0 byte of ue4m3 exponent field 0, per layer (W1, W2)
  float gu_mul, out_mul;  // gu -> argument of tanh; h code units -> output
  float h_top, h_top6;    // clamp^2 in h units, and a sixth of it
  uint32_t zero;          // 0, see cp_addr
  int keep_h;             // h scratch: L2 evict_last
  int packed;             // format of s2
  int pf1, pf2;           // L2 prefetch distance in chunks (phase 1: the expert's first block only)
};

// Packed W2 scales: two bytes hold the low 4 bits of the scale bytes of columns j, j + 1 (low nibbles) and
// j + 384, j + 385 (high nibbles); every scale byte is 0x70 | nibble. Returns the four bytes in that order.
__device__ __forceinline__ uint32_t unpack_s2(uint32_t v) {
  return (v & 0x0F0Fu) | ((v & 0xF0F0u) << 12) | 0x70707070u;
}

template <int RED, int XT>
__global__ void __launch_bounds__(NT, 1) fpf7_kernel(const __grid_constant__ Args a) {
  extern __shared__ __align__(128) uint8_t smem_buf[];
  constexpr int RP = RING1<XT>;
  static_assert(RP >= 2 && PPC % RP == 0, "layout");
  uint8_t* const xc = smem_buf;                  // [XT][BM][LDX] x codes
  uint8_t* const xsm = smem_buf + XT * BM * LDX; // [XT][BM][48] x scales
  Misc& ms = *reinterpret_cast<Misc*>(smem_buf + ALL);
  const int blk = blockIdx.x;
  if (blk * BM >= *a.ntp) return;
  const int e = a.expert_ids[blk];
  if (e < 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < BM) ms.rows[tid] = a.sorted_ids[blk * BM + tid];
  __syncthreads();
  int nr = 0;  // valid rows form a prefix of the block
  if (ms.rows[BM - 1] < a.S) {
    nr = BM;
  } else {
#pragma unroll
    for (int st = BM / 2; st > 0; st >>= 1)
      if (ms.rows[nr + st - 1] < a.S) nr += st;
  }
  if (nr == 0) return;
  const int nmt = (nr + 15) >> 4;             // 16-row tiles to compute
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < NG * RP; ++i) {
      mbar_init(&ms.full1[i], NT / NG);
      mbar_init(&ms.empty1[i], NW / NG);
    }
#pragma unroll 1
    for (int i = 0; i < RS; ++i) {
      mbar_init(&ms.full2[i], (NW - NMW) * 32);
      mbar_init(&ms.empty2[i], NMW);
    }
    mbar_init(&ms.p1done, NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    // a free scratch slot (%smid is no substitute: it may change when a block is preempted)
    int s = blk % a.nslots;
    while (atomicCAS(a.lock + s, 0, 1) != 0) s = s + 1 == a.nslots ? 0 : s + 1;
    ms.slot = s;
  }
  // ---- x of the block; rows past nr repeat row 0, so they never add live neurons
  if (tid < BM) {
    const int sl = ms.rows[tid < nr ? tid : 0];
    ms.rs[tid] = a.rs[sl / a.topk] * a.gu_mul;
    ms.tw[tid] = a.out_mul * (RED ? a.tw[sl] : 1.f);
  }
  for (int i = tid; i < XT * 16 * nmt * 27; i += NT) {
    const int t = i / (16 * nmt * 27), r = i / 27 - t * 16 * nmt, s = i % 27;
    const size_t row = static_cast<size_t>(ms.rows[r < nr ? r : 0] / a.topk) * XT + t;
    if (s < 24)
      cp16(cp_addr(xc + (t * BM + r) * LDX + 16 * s, a.zero), a.xq + row * (H / 2) + 16 * s);
    else
      cp16(cp_addr(xsm + (t * BM + r) * 48 + 16 * (s - 24), a.zero), a.xs + row * 48 + 16 * (s - 24));
  }
  cp_wait_all();
  __syncthreads();
  HMem& hm = reinterpret_cast<HMem*>(a.scratch)[ms.slot];
  const uint32_t off1 = (128u - a.base1) * 0x01010101u, off2 = (128u - a.base2) * 0x01010101u;
  const uint64_t ph = a.keep_h ? evict_last() : evict_normal();
  const bool lead = blk == 0 || a.expert_ids[blk - 1] != e;

  // ==================================================================== phase 1: h = relu2(x W1^T)
  // chunk group g1 (chunks g1, g1 + 8, ...), 32-n half nh, all rows
  {
    const int nh = warp & 1, g1 = warp >> 1;
    uint8_t* const ring = smem_buf + XT * XBYTES + g1 * RP * P1;
    const uint8_t* xl = xc + (lane & 15) * LDX + 16 * (lane >> 4);
    const uint8_t* xsl = xsm + (g + 8 * (q & 1)) * 48;
    const uint8_t* w1e = a.w1 + static_cast<size_t>(e) * (48 * 32768);
    const uint8_t* s1e = a.s1 + static_cast<size_t>(e) * (24 * 4096);
    unsigned long long *full = ms.full1 + g1 * RP, *empty = ms.empty1 + g1 * RP;
    const uint32_t ring_w = cp_addr(ring + 1024 * nh + 16 * lane, a.zero);
    const uint32_t ring_s = cp_addr(ring + 512 * PS + 64 * nh + 16 * lane, a.zero);
    // half of a piece (the group's two warps load it together); w and sc point at the piece, par: phase of its slot
    auto load = [&](int slot, const uint8_t* w, const uint8_t* sc, uint32_t par, bool pf) {
      mbar_wait(empty + slot, par ^ 1u);
      const uint32_t dst = ring_w + slot * P1;
#pragma unroll
      for (int j = 0; j < PS / 2; ++j) {
        cp16(dst + 512 * j, w + 32768 * j);
        if (pf) pf_l2(w + 32768 * j + 512 * a.pf1);
      }
      cp16_if(lane < 4, ring_s + slot * P1, sc);
      cp_arrive_noinc(full + slot);
    };
    const uint8_t* w = w1e + 512 * g1 + 65536 * nh + 16 * lane;
    const uint8_t* sc = s1e + 64 * g1 + 4096 * nh + 16 * (lane & 3);
    const bool pf = lead && a.pf1 > 0 && (lane & 7) == 0;
#pragma unroll
    for (int p = 0; p < RP - 1; ++p) load(p, w + PS * 32768 * p, sc + PS / 2 * 4096 * p, 0u, false);
#pragma unroll 1
    for (int cc = 0; cc < NCH / NG; ++cc) {
      const int c = cc * NG + g1;
      const uint32_t odd = cc & (PPC / RP) & 1;  // slot phase at the start of the chunk
      float d[4][4][4];
#pragma unroll
      for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int t = 0; t < 4; ++t) d[m][t][0] = d[m][t][1] = d[m][t][2] = d[m][t][3] = 0.f;
#pragma unroll
      for (int p = 0; p < PPC; ++p) {
        const int slot = p % RP, pn = p + RP - 1;  // pn: the piece loaded now, into the slot consumed last
        if (pn < PPC)
          load(pn % RP, w + PS * 32768 * pn, sc + PS / 2 * 4096 * pn, odd ^ (pn / RP & 1), pf && c + a.pf1 < NCH);
        else if (cc + 1 < NCH / NG)
          load(pn % RP, w + PS * 32768 * (pn - PPC) + 512 * NG, sc + PS / 2 * 4096 * (pn - PPC) + 64 * NG,
               odd ^ (pn / RP & 1), pf && c + NG + a.pf1 < NCH);
        mbar_wait(full + slot, odd ^ (p / RP & 1));
        const uint8_t* piece = ring + slot * P1;
        const uint8_t* pl = piece + lane * 16 + 8 * nh;
        const uint32_t* ps = reinterpret_cast<const uint32_t*>(piece + PS * 512 + 8 * g + 4 * nh);
        const uint2 v0 = *reinterpret_cast<const uint2*>(pl), v1 = *reinterpret_cast<const uint2*>(pl + 512);
        const uint2 v2 = *reinterpret_cast<const uint2*>(pl + 1024), v3 = *reinterpret_cast<const uint2*>(pl + 1536);
        const uint32_t s0 = mx2nv(ps[0], off1), s1 = mx2nv(ps[16], off1);
        const uint32_t b[4][2] = {{prmt(v0.x, v1.x, 0x6420u), prmt(v2.x, v3.x, 0x6420u)},
                                  {prmt(v0.x, v1.x, 0x7531u), prmt(v2.x, v3.x, 0x7531u)},
                                  {prmt(v0.y, v1.y, 0x6420u), prmt(v2.y, v3.y, 0x6420u)},
                                  {prmt(v0.y, v1.y, 0x7531u), prmt(v2.y, v3.y, 0x7531u)}};
        const uint32_t sf[4] = {prmt(s0, s1, 0x4400u), prmt(s0, s1, 0x5511u), prmt(s0, s1, 0x6622u),
                                prmt(s0, s1, 0x7733u)};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (m >= nmt) break;
#pragma unroll
          for (int xt = 0; xt < XT; ++xt) {
            uint32_t af[4];
            ldsm_x4(af, xl + (xt * BM + 16 * m) * LDX + 32 * p);
            const uint32_t sa = *reinterpret_cast<const uint32_t*>(xsl + (xt * BM + 16 * m) * 48 + 4 * p);
#pragma unroll
            for (int tt = 0; tt < 4; ++tt) mma_nv4(d[m][tt], af, b[tt][0], b[tt][1], sa, sf[tt]);
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + slot);
      }
      w += 512 * NG;
      sc += 64 * NG;
      // ---- h of rows g, g + 8 of every tile, k = 64 c + 32 nh + 8 t + 2 q + o
      uint32_t any = 0u;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nmt) break;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int rr = 16 * m + 8 * rh + g;
          const float rs = ms.rs[rr];
          float v[4][2], am = 0.f;
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            v[t][0] = tanh_approx(d[m][t][2 * rh] * rs);
            v[t][1] = tanh_approx(d[m][t][2 * rh + 1] * rs);
            am = max3(am, v[t][0], v[t][1]);
          }
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
          const uint32_t code = ue4m3_code(am * am * a.h_top6);
          const float iv = a.h_top * rcp(ue4m3_val(code));
          // signed squares; ReLU = clearing the nibbles with a sign bit
          auto y = [&](int t, int o) { return v[t][o] * fabsf(v[t][o]) * iv; };
          uint32_t w = e2m1x2(y(0, 0), y(1, 0)) | (e2m1x2(y(0, 1), y(1, 1)) << 8) |
                       (e2m1x2(y(2, 0), y(3, 0)) << 16) | (e2m1x2(y(2, 1), y(3, 1)) << 24);
          w &= ((w >> 3) & 0x11111111u) + 0x77777777u;
          st(hm.code[c][nh][rr] + 4 * q, w, ph);
          const uint32_t code2 = __shfl_xor_sync(0xffffffffu, code, 2);
          if (q == 0) st(hm.scale[c][rr][nh], static_cast<uint16_t>(code | (code2 << 8)), ph);
          any |= w;
        }
      }
      const uint32_t nz = any | (any >> 1) | (any >> 2);
      // nibble i -> bit 8 r + o: (0,0) (1,0) (0,1) (1,1) (2,0) (3,0) (2,1) (3,1)
      const uint32_t b = (nz & 1u) | ((nz >> 4 & 1u) << 8) | ((nz >> 8 & 1u) << 1) | ((nz >> 12 & 1u) << 9) |
                         ((nz >> 16 & 1u) << 16) | ((nz >> 20 & 1u) << 24) | ((nz >> 24 & 1u) << 17) |
                         ((nz >> 28 & 1u) << 25);
      const uint32_t live = redux_or(b << (2 * q));
      if (lane == 0) ms.live[c][nh] = live;
    }
  }
  __threadfence();
  __syncwarp();
  if (lane == 0) mbar_arrive(&ms.p1done);
  uint8_t* const ring = smem_buf;

  if (warp >= NMW) {
    // ================================================================== phase 2, loads
    // rows 32 hk + lane of every chunk, column half ch of the pass; only rows with a nonzero h in the block are read
    mbar_wait(&ms.p1done, 0);
    const int hk = warp & 1, ch = (warp >> 1) & 1, row = 32 * hk + lane;
    const uint8_t* w2e = a.w2 + static_cast<size_t>(e) * (static_cast<size_t>(I) * 384);
    const int s2_row = a.packed ? 384 : 768;
    const uint8_t* s2e = a.s2 + static_cast<size_t>(e) * (128 * s2_row);
    auto alive = [&](int c) -> bool { return (ms.live[c][hk] >> lane) & 1u; };
    auto src = [&](int u) {
      return w2e + static_cast<size_t>(64 * (u % NCH) + row) * 384 + CB * (u / NCH) + 16 * NCH2 * ch;
    };
    constexpr int NU = NP * NCH;
#pragma unroll 1
    for (int u = 0; u < NU; ++u) {
      const int slot = u % RS, c = u % NCH, ps = u / NCH;
      mbar_wait(&ms.empty2[slot], ((u / RS) & 1) ^ 1);
      uint8_t* dst = ring + slot * P2;
      if (alive(c)) {
        const uint8_t* w = src(u);
        const uint32_t d = cp_addr(dst + LD2 * row + 16 * NCH2 * ch, a.zero);
#pragma unroll
        for (int j = 0; j < NCH2; ++j) cp16(d + 16 * j, w + 16 * j);
      }
      // scales of k32 group hk: 16 NCH2 bytes of the low-nibble columns, then of the high ones
      if (lane < (a.packed ? NCH2 : 2 * NCH2)) {
        const int hi = lane >= NCH2 ? 1 : 0;
        cp16(cp_addr(dst + 64 * LD2 + CB * (2 * hk + hi) + 16 * (NCH2 * ch + lane - hi * NCH2), a.zero),
             s2e + (2 * c + hk) * s2_row + CB * ps + 16 * NCH2 * ch + 384 * hi + 16 * (lane - hi * NCH2));
      }
      cp16(cp_addr(dst + PH + 32 * (32 * ch + lane) + 16 * hk, a.zero), hm.code[c][hk][32 * ch + lane], ph);
      if (warp == NMW && lane < BM / 4)
        cp16(cp_addr(dst + PH + BM * 32 + 16 * lane, a.zero), hm.scale[c][4 * lane], ph);
      cp_arrive_noinc(&ms.full2[slot]);
      if (a.pf2 > 0 && u + a.pf2 < NU && alive((u + a.pf2) % NCH)) {
        const uint8_t* w = src(u + a.pf2);
#pragma unroll
        for (int j = 0; j < 16 * NCH2; j += 64) pf_l2(w + j);
      }
    }
    return;
  }

  // ==================================================================== phase 2: out = h W2^T
  // all rows, column group warp of the pass
  const uint64_t pol = evict_last();
  int slot = 0;
  uint32_t par = 0;
#pragma unroll 1
  for (int ps = 0; ps < NP; ++ps) {
    float acc[4][4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
      for (int t = 0; t < 4; ++t) acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f;
#pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
      mbar_wait(&ms.full2[slot], par);
      const uint8_t* piece = ring + slot * P2;
      uint32_t b[4][2];
#pragma unroll
      for (int G = 0; G < 2; ++G) {
        uint32_t r[4];
        ldsm_x4_t(r, piece + (32 * G + lane) * LD2 + 16 * warp);
        const uint32_t pe = prmt(r[0], r[2], 0x6420u), qe = prmt(r[1], r[3], 0x6420u);
        const uint32_t po = prmt(r[0], r[2], 0x7531u), qo = prmt(r[1], r[3], 0x7531u);
        b[0][G] = bitsel(0x0F0F0F0Fu, pe, qe << 4);
        b[1][G] = bitsel(0x0F0F0F0Fu, po, qo << 4);
        b[2][G] = bitsel(0x0F0F0F0Fu, pe >> 4, qe);
        b[3][G] = bitsel(0x0F0F0F0Fu, po >> 4, qo);
      }
      // bytes: lo col, lo col + 1, hi col, hi col + 1 of k32 group 0 / 1
      const uint16_t* sp = reinterpret_cast<const uint16_t*>(piece + 64 * LD2 + 16 * warp + 2 * g);
      auto s2 = [&](const uint16_t* v) {
        return a.packed ? unpack_s2(v[0]) : v[0] | (static_cast<uint32_t>(v[CB / 2]) << 16);
      };
      const uint32_t w0 = mx2nv(s2(sp), off2), w1 = mx2nv(s2(sp + CB), off2);
      const uint32_t sf[4] = {prmt(w0, w1, 0x4400u), prmt(w0, w1, 0x5511u), prmt(w0, w1, 0x6622u),
                              prmt(w0, w1, 0x7733u)};
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nmt) break;
        uint32_t af[4];
        ldsm_x4(af, piece + PH + (16 * m + (lane & 15)) * 32 + 16 * (lane >> 4));
        const uint32_t sfa = reinterpret_cast<const uint32_t*>(piece + PH + BM * 32)[16 * m + g + 8 * (q & 1)];
#pragma unroll
        for (int t = 0; t < 4; ++t) mma_nv4(acc[m][t], af, b[t][0], b[t][1], sfa, sf[t]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&ms.empty2[slot]);
      if (++slot == RS) slot = 0, par ^= 1u;
    }
    // ---- flush: columns 16 warp + 4 q + 0..3 of the pass and 384 + same, rows g, g + 8 of every tile
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int rr = 16 * m + 8 * rh + g;
        if (rr >= nr) continue;
        const int sl = ms.rows[rr];
        const float f = ms.tw[rr];
        __nv_bfloat16* o = a.out + static_cast<size_t>(RED ? sl / a.topk : sl) * a.ldo + CB * ps + 16 * warp + 4 * q;
        const float(*z)[4] = acc[m];
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const __nv_bfloat162 v0 = __floats2bfloat162_rn(z[2 * hi][2 * rh] * f, z[2 * hi + 1][2 * rh] * f);
          const __nv_bfloat162 v1 = __floats2bfloat162_rn(z[2 * hi][2 * rh + 1] * f, z[2 * hi + 1][2 * rh + 1] * f);
          const uint32_t x0 = *reinterpret_cast<const uint32_t*>(&v0), x1 = *reinterpret_cast<const uint32_t*>(&v1);
          void* p = o + 384 * hi;
          if constexpr (RED == 1) {
            asm volatile("red.global.add.noftz.L2::cache_hint.v2.bf16x2 [%0], {%1, %2}, %3;\n" ::"l"(p), "r"(x0),
                         "r"(x1), "l"(pol)
                         : "memory");
          } else {
            *reinterpret_cast<uint2*>(p) = make_uint2(x0, x1);
          }
        }
      }
  }
  // the scratch slot is free once every MMA warp is past its last read of h
  bar_sync(2, NMW * 32);
  if (warp == 0 && lane == 0) atomicExch(a.lock + ms.slot, 0);
}

template <int RED, int XT>
int launch_t(const Args& a, int nblocks, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(fpf7_kernel<RED, XT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) !=
        cudaSuccess)
      return 3;
    attr = true;
  }
  fpf7_kernel<RED, XT><<<nblocks, NT, SMEM_MAX, st>>>(a);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

size_t lock_bytes(int nslots) { return (static_cast<size_t>(nslots) * 4 + 255) & ~static_cast<size_t>(255); }

}  // namespace

extern "C" {

int fpf7_bm() { return BM; }  // slots per align block

// size of the scratch buffer for a device with nslots SMs; the caller clears it once
long long fpf7_scratch_bytes(int nslots) { return lock_bytes(nslots) + static_cast<size_t>(nslots) * sizeof(HMem); }

// x [M, 768] BF16 -> xq [M, terms, 384], xs [M, terms, 48], rs [M] fp32; zero: optional [M, 768] BF16 buffer to
// clear (the target of the atomics)
int fpf7_xprep(const void* x, int ldx, int M, int terms, void* xq, void* xs, void* rs, void* zero, int ldz,
               void* stream) {
  if (M <= 0) return 0;
  if (ldx % 8 != 0 || ldz % 8 != 0) return 1;
  xprep_kernel<<<(M + 3) / 4, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x), ldx, M, static_cast<uint8_t*>(xq), static_cast<uint8_t*>(xs),
      static_cast<float*>(rs), static_cast<__nv_bfloat16*>(zero), ldz, terms);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

// variant: bit 0 = atomics into [tokens, 768] (else [slots, 768]); bit 1 = keep the h scratch in L2 (evict_last);
// bit 2 = x in two terms (as given to fpf7_xprep).
// smax1 / smax2: largest E8M0 byte of the layer's W1 / W2 scales (<= 127). nblocks: size of expert_ids.
int fpf7_launch(int variant, const void* xq, const void* xs, const void* rs, int topk, const void* sorted_ids,
                const void* expert_ids, const void* ntp, const void* W1, const void* S1, const void* W2,
                const void* S2, int packed, int smax1, int smax2, const void* topk_weights, void* out,
                int ldo, int S, float clamp, int nblocks, int pf1, int pf2, void* scratch, int nslots, void* stream) {
  if (nblocks <= 0) return 0;
  if (ldo % 4 != 0 || smax1 > 127 || smax2 > 127 || smax1 < 16 || smax2 < 16) return 1;
  Args a;
  a.xq = static_cast<const uint8_t*>(xq);
  a.xs = static_cast<const uint8_t*>(xs);
  a.rs = static_cast<const float*>(rs);
  a.sorted_ids = static_cast<const int*>(sorted_ids);
  a.expert_ids = static_cast<const int*>(expert_ids);
  a.ntp = static_cast<const int*>(ntp);
  a.w1 = static_cast<const uint8_t*>(W1);
  a.s1 = static_cast<const uint8_t*>(S1);
  a.w2 = static_cast<const uint8_t*>(W2);
  a.s2 = static_cast<const uint8_t*>(S2);
  a.packed = packed;
  a.tw = static_cast<const float*>(topk_weights);
  a.out = static_cast<__nv_bfloat16*>(out);
  a.lock = static_cast<int*>(scratch);
  a.scratch = static_cast<uint8_t*>(scratch) + lock_bytes(nslots);
  a.nslots = nslots;
  a.topk = topk;
  a.ldo = ldo;
  a.S = S;
  a.base1 = smax1 - 15;
  a.base2 = smax2 - 15;
  a.keep_h = (variant >> 1) & 1;
  a.pf1 = pf1;
  a.pf2 = pf2;
  // ue4m3 exponent field f = e8 - base is the factor 2^(f - 7): 2^(e8 - 127) = 2^(f - 7) 2^(base - 120)
  a.gu_mul = ldexpf(1.f / clamp, smax1 - 15 - 120);
  // h <= clamp^2: scale h by the largest power of two that keeps clamp^2 / 6 inside ue4m3 (<= 448)
  int sh = 0;
  while (sh < 30 && ldexpf(clamp * clamp / 6.f, sh + 1) <= 448.f) ++sh;
  while (ldexpf(clamp * clamp / 6.f, sh) > 448.f) --sh;
  a.h_top = ldexpf(clamp * clamp, sh);
  a.h_top6 = a.h_top / 6.f;
  a.zero = 0;
  a.out_mul = ldexpf(1.f, smax2 - 15 - 120 - sh);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (variant & 4) return (variant & 1) ? launch_t<1, 2>(a, nblocks, st) : launch_t<0, 2>(a, nblocks, st);
  return (variant & 1) ? launch_t<1, 1>(a, nblocks, st) : launch_t<0, 1>(a, nblocks, st);
}

}  // extern "C"
