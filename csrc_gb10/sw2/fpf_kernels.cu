// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// round 4: fused routed-expert prefill (W13 -> clamped ReLU^2 -> W2) for NemoChonk.
//
// One CTA = one moe_align block of BM = 32 slots of one expert. For each chunk of 32 intermediate
// neurons it computes gu = x W1^T (K = 768), h = bf16(relu(bf16(c tanh(bf16(gu) / c)))^2) and accumulates
// out += h W2[chunk rows] (N = 768) in registers, so the [slots, 4096] intermediate never touches DRAM.
// Both GEMMs run as block-scaled FP8 MMA (mma.sync kind::mxf8f6f4, e4m3 activations x e2m1 weights,
// E8M0 scales per 32 k): x is quantized to MXFP8 per (row, 32 columns) once per block, h per (row, chunk),
// both with E8M0 = ceil(log2(amax / 448)) (same rule as Humming's dynamic MXFP8 input quant / SW2_A8).
// The weights are read in place, no copy: W1 in Humming's A16 MXFP4 layout, W2 in SPARSE_W2's k-major layout.
//
// W1 (Humming, decoded and verified against the checkpoint by bench/w1_layout.py):
//   int32 [E][K/16][N/64][32 lanes][4]; nibble p of int jj of lane (g = lane/4, q = lane%4) in slice s,
//   block b: n = 64 b + 8 (2 jj + ((p >> 1) & 1)) + g, k = 16 s + 2 q + (p >> 2) + 8 (p & 1).
//   scale uint8 [E][K/32][N], within each 64-n block position 8 a + t holds n = 8 t + a.
// W2: uint8 [E][K2 = 4096][384] (byte j of row k: low nibble col j, high nibble col j + 384),
//   scale [E][K2/32][768].
// MMA k order inside each 32-k block (any permutation works if A and B agree): MMA position
//   16 h + 4 q + 2 a + b  <->  k = 16 h + 8 a + 2 q + b. It matches the W1 nibble order and the
//   ldmatrix.trans byte order of the k-major W2 tile, so neither weight needs a shuffle in registers.
// e2m1 operands sit in bits [5:2] of their 8-bit container (probed on GB10, kern/mma_fmt.cu).
// Scale operands (probed): B column n from lane 4 n, A row r from lane 4 r (r < 8) / 4 (r - 8) + 1.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace {

constexpr int H = 768;        // hidden (W1 K, W2 N)
constexpr int I = 4096;       // intermediate (W1 N, W2 K)
constexpr int BM = 32;
constexpr int NC = 32;        // intermediate per chunk
constexpr int NCH = I / NC;   // 128 chunks
constexpr int NT = 512;
constexpr int NW = NT / 32;   // 16 warps
#ifdef FPF_X4
// FPF_X4 (experiment): x as MXFP4 (e2m1 + E8M0 per 32), W1 on the FP4-rate MMA (m16n8k64 kind::mxf4nvf4)
constexpr int XQ_LD = H / 2 + 16;
#else
constexpr int XQ_LD = H + 16;
#endif
constexpr int HQ_LD = 48;
constexpr int W2_ROW = H / 2;  // 384 B

struct __align__(16) Smem {
  uint8_t xq[BM][XQ_LD];               // 25088
  uint8_t w1t[2][24][32][2][8];        // 24576 [stage][k32 group][lane][slice in group][ints 2 half, 2 half + 1]
  uint8_t w2t[2][NC][W2_ROW];          // 24576 (16 B chunks XOR-swizzled by row & 7)
  float2 red[2][2][4][2][2][32];       // 16384 W1 K-quarter partials [m-tile][n-tile pair][kq][n-tile][row half][lane]
  uint8_t s1t[2][H / 32][64];          // 3072
  uint8_t s2t[2][H];                   // 1536
  uint8_t hq[2][BM][HQ_LD];            // 3072
  uint8_t xs[BM][H / 32];              // 768
  uint8_t hs[2][BM];                   // 64
  int rows[BM];                        // 128
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }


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
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                          const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_u32(p)));
}

// D += A(e4m3, 16x32) * B(e2m1 in 8-bit containers, 32x8), E8M0 scales (byte BIDA of sfa, byte BIDB of sfb)
template <int BIDB, int BIDA = 0>
__device__ __forceinline__ void mma_mx(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                       uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%13, 0}, {%11}, {%12, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BIDB), "n"(BIDA));
}

// D += A(e2m1 packed, 16x64) * B(e2m1 packed, 64x8), E8M0 scale_vec::2X: k halves from bytes BIDA, BIDA + 1 of
// sfa (row lanes) and BIDB, BIDB + 1 of sfb (col lanes)
template <int BIDB, int BIDA>
__device__ __forceinline__ void mma_mx4(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%13, 0}, {%11}, {%12, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BIDB), "n"(BIDA));
}

// two floats -> one byte of e2m1 (lo in bits [3:0])
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u32.u8 %0, t;\n}\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

// MXFP4 scale: E = ceil(log2(amax / 6)) (amax = f 2^e, 6 = 1.5 2^2 -> E = e - 2 + (f > 1.5)), floor E8M0 28
__device__ __forceinline__ float mx_scale4(float amax, uint32_t& e8) {
  const uint32_t b = __float_as_uint(amax);
  const int eb = static_cast<int>(b >> 23) - 2 + ((b & 0x7FFFFFu) > 0x400000u ? 1 : 0);
  e8 = static_cast<uint32_t>(max(eb, 28));
  return __uint_as_float((254u - e8) << 23);
}

// e2m1 nibbles -> 8-bit containers (bits [5:2]); FPF_NOMASK leaves the neighbouring nibble bits in [7:6] / [1:0]
#ifdef FPF_NOMASK
#define E2_LO(v) ((v) << 2)
#define E2_HI(v) ((v) >> 2)
#else
#define E2_LO(v) (((v) << 2) & 0x3C3C3C3Cu)
#define E2_HI(v) (((v) >> 2) & 0x3C3C3C3Cu)
#endif

// MXFP8 scale of a group: E = ceil(log2(max(amax / 448, 1e-30))); returns 2^-E and the E8M0 byte.
// Integer form (same value for every finite amax >= 0): amax = f 2^e, f in [1, 2), 448 = 1.75 2^8 ->
// E = e - 8 + (f > 1.75); E + 127 >= 28 is the 1e-30 floor (E = -99), which also covers 0 and denormals.
__device__ __forceinline__ float mx_scale(float amax, uint32_t& e8) {
  const uint32_t b = __float_as_uint(amax);
  const int eb = static_cast<int>(b >> 23) - 8 + ((b & 0x7FFFFFu) > 0x600000u ? 1 : 0);
  e8 = static_cast<uint32_t>(max(eb, 28));
  return __uint_as_float((254u - e8) << 23);
}

__device__ __forceinline__ uint16_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %2, %1;\nmov.b16 %0, t;\n}\n"
      : "=h"(r)
      : "f"(lo), "f"(hi));
  return r;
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


// one W1 k32 step of a warp: n-tiles 2 JP, 2 JP + 1 of the chunk, A scale byte J & 3 of sfa word J >> 2
#define FPF_W1_STEP(J)                                                                                   \
  {                                                                                                      \
    const int s32 = kq * 6 + (J);                                                                        \
    uint32_t af[4];                                                                                      \
    ldsm_x4(af, xa + 32 * s32);                                                                          \
    const uint4 u = *reinterpret_cast<const uint4*>(&w1[s32][lane][0][0]);                              \
    const uint32_t v0 = JP ? u.y : u.x, v1 = JP ? u.w : u.z;                                             \
    const uint32_t l0 = E2_LO(v0), h0 = E2_HI(v0), l1 = E2_LO(v1), h1 = E2_HI(v1);                      \
    const uint32_t sfb = *reinterpret_cast<const uint16_t*>(s1 + 64 * s32);                              \
    const uint32_t sfa = (J) < 4 ? sfa_lo : sfa_hi;                                                      \
    mma_mx<0, (J) & 3>(dd[(J) & 1][0], af, prmt(l0, h0, 0x6420u), prmt(l1, h1, 0x6420u), sfa, sfb);      \
    mma_mx<1, (J) & 3>(dd[(J) & 1][1], af, prmt(l0, h0, 0x7531u), prmt(l1, h1, 0x7531u), sfa, sfb);      \
  }

// FPF_X4: one k64 step J of a warp (k32 groups 6 kq + 2 J, + 1): A from xq, B = one prmt per register
#define FPF_W1_STEP4(J, SFA, BIDA)                                                                       \
  {                                                                                                      \
    const int st = kq * 3 + (J);                                                                         \
    uint32_t af[4];                                                                                      \
    ldsm_x4(af, xa + 32 * st);                                                                           \
    const uint4 u0 = *reinterpret_cast<const uint4*>(&w1[2 * st][lane][0][0]);                          \
    const uint4 u1 = *reinterpret_cast<const uint4*>(&w1[2 * st + 1][lane][0][0]);                      \
    const uint32_t v0a = JP ? u0.y : u0.x, v1a = JP ? u0.w : u0.z;                                       \
    const uint32_t v0b = JP ? u1.y : u1.x, v1b = JP ? u1.w : u1.z;                                       \
    const uint32_t g0 = *reinterpret_cast<const uint16_t*>(s1 + 64 * (2 * st));                         \
    const uint32_t g1 = *reinterpret_cast<const uint16_t*>(s1 + 64 * (2 * st + 1));                     \
    const uint32_t sfb = prmt(g0, g1, 0x5140u);                                                          \
    mma_mx4<0, BIDA>(dd[(J) & 1][0], af, prmt(v0a, v1a, 0x6420u), prmt(v0b, v1b, 0x6420u), SFA, sfb);    \
    mma_mx4<2, BIDA>(dd[(J) & 1][1], af, prmt(v0a, v1a, 0x7531u), prmt(v0b, v1b, 0x7531u), SFA, sfb);    \
  }

// Packed W2 scales: two bytes hold the low 4 bits of the scale bytes of columns j, j + 1 (low nibbles) and
// j + 384, j + 385 (high nibbles); every scale byte is 0x70 | nibble. Returns the four bytes in that order.
__device__ __forceinline__ uint32_t unpack_s2(uint32_t v) {
  return (v & 0x0F0Fu) | ((v & 0xF0F0u) << 12) | 0x70707070u;
}

__global__ void __launch_bounds__(NT, 1)
    fpf_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int topk, const int* __restrict__ sorted_ids,
               const int* __restrict__ expert_ids, const int* __restrict__ ntp, const uint32_t* __restrict__ W1,
               const uint8_t* __restrict__ S1, const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
               __nv_bfloat16* __restrict__ out, int ldo, int S, float clamp, float inv_clamp,
               __nv_bfloat16* __restrict__ gu_dbg, int packed) {
  extern __shared__ __align__(128) uint8_t smem_buf[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_buf);
  const int blk = blockIdx.x;
  if (blk * BM >= __ldg(ntp)) return;
  const int e = __ldg(expert_ids + blk);
  if (e < 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  if (tid < BM) sm.rows[tid] = __ldg(sorted_ids + blk * BM + tid);

  const uint32_t* W1e = W1 + static_cast<size_t>(e) * (I * H / 8);
  const uint8_t* S1e = S1 + static_cast<size_t>(e) * (H / 32) * I;
  const uint8_t* W2e = W2 + static_cast<size_t>(e) * I * W2_ROW;
  const uint8_t* S2e = S2 + static_cast<size_t>(e) * (I / 32) * (packed ? W2_ROW : H);

  // per-thread copy offsets (chunk independent): W1 3 x 8 B, W2 up to 2 x 16 B
  uint32_t w1_src[3], w1_dst[3], w2_src[2], w2_dst[2];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = tid + j * NT, s = i >> 5, t = i & 31;
    w1_src[j] = (s * (I / 64)) * 128 + t * 4;  // ints, + b * 128 + 2 half
    w1_dst[j] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(&sm.w1t[0][s >> 1][t][s & 1][0]) - smem_buf);
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = min(tid + j * NT, NC * (W2_ROW / 16) - 1), r = i / (W2_ROW / 16), cc = i % (W2_ROW / 16);
    w2_src[j] = r * W2_ROW + cc * 16;
    w2_dst[j] = static_cast<uint32_t>(&sm.w2t[0][r][(cc ^ (r & 7)) * 16] - smem_buf);
  }
  const bool w2_second = tid + NT < NC * (W2_ROW / 16);
  auto load_w1 = [&](int c) {
    const int b = c >> 1, half = c & 1;
    const uint32_t* w1s = W1e + b * 128 + 2 * half;
    uint8_t* w1d = smem_buf + (c & 1) * sizeof(sm.w1t[0]);
#ifdef FPF_EXP_W1X16
    // experiment only (wrong results): one 16 B copy per (slice, lane) of block b every other chunk
    if (half == 0) {
#pragma unroll
      for (int j = 0; j < 3; ++j) cp_async16(smem_buf + 16 * (tid + j * NT), W1e + b * 128 + w1_src[j]);
    }
#else
#pragma unroll
    for (int j = 0; j < 3; ++j) cp_async8(w1d + w1_dst[j], w1s + w1_src[j]);
#endif
    if (tid < 96) {
      const int gg = tid >> 2, part = tid & 3;
      cp_async16(&sm.s1t[c & 1][gg][part * 16], S1e + static_cast<size_t>(gg) * I + 64 * b + part * 16);
    }
  };
  auto load_w2 = [&](int c) {
    const uint8_t* w2s = W2e + static_cast<size_t>(c) * NC * W2_ROW;
    uint8_t* w2d = smem_buf + (c & 1) * sizeof(sm.w2t[0]);
    cp_async16(w2d + w2_dst[0], w2s + w2_src[0]);
    if (w2_second) cp_async16(w2d + w2_dst[1], w2s + w2_src[1]);
    const int s2_row = packed ? W2_ROW : H;
    if (tid >= 128 && tid < 128 + s2_row / 16)
      cp_async16(&sm.s2t[c & 1][(tid - 128) * 16], S2e + static_cast<size_t>(c) * s2_row + (tid - 128) * 16);
  };

  load_w1(0);
  cp_commit();
  __syncthreads();  // rows

  // ---- x -> MXFP8 (xq in MMA k order, xs)
  for (int r = warp; r < BM; r += NW) {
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
#ifdef FPF_X4
      const float inv = mx_scale4(amax, e8);
      sm.xs[r][lane] = static_cast<uint8_t>(e8);
      // byte 4 q + j of the group's 16 bytes: MMA positions 8 q + 2 j, + 1 <-> k pairs (2q, 2q+8), (2q+1, 2q+9),
      // (16+2q, 24+2q), (17+2q, 25+2q) = the nibble order of one W1 int pair (prmt 0x6420 / 0x7531)
      uint32_t w4[4];
#pragma unroll
      for (int qq = 0; qq < 4; ++qq)
        w4[qq] = e2m1x2(v[2 * qq] * inv, v[2 * qq + 8] * inv) | (e2m1x2(v[2 * qq + 1] * inv, v[2 * qq + 9] * inv) << 8) |
                 (e2m1x2(v[16 + 2 * qq] * inv, v[24 + 2 * qq] * inv) << 16) |
                 (e2m1x2(v[17 + 2 * qq] * inv, v[25 + 2 * qq] * inv) << 24);
      *reinterpret_cast<uint4*>(&sm.xq[r][lane * 16]) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
    }
  }
#else
      const float inv = mx_scale(amax, e8);
      sm.xs[r][lane] = static_cast<uint8_t>(e8);
      uint32_t wd[8];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
          const int k0 = 16 * hh + 2 * qq;
          wd[hh * 4 + qq] = static_cast<uint32_t>(e4m3x2(v[k0] * inv, v[k0 + 1] * inv)) |
                            (static_cast<uint32_t>(e4m3x2(v[k0 + 8] * inv, v[k0 + 9] * inv)) << 16);
        }
      uint4* dst = reinterpret_cast<uint4*>(&sm.xq[r][lane * 32]);
      dst[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
      dst[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
    }
  }
#endif
  __syncthreads();  // xq, xs

  // W1 role: m-tile mt1, n-tile pair jp (chunk n-tiles 2 jp, 2 jp + 1), K quarter kq (k32 groups 6 kq .. 6 kq + 5);
  // after the K reduction the warp owns n-tile 2 jp + (kq >> 1), row half kq & 1 (rows r1a or r1b)
  const int mt1 = warp & 1, jp = (warp >> 1) & 1, kq = warp >> 2;
  const int r1a = mt1 * 16 + g, r1b = r1a + 8;
  const uint8_t* xa = &sm.xq[mt1 * 16 + (lane & 15)][16 * (lane >> 4)];
  uint32_t sfa_lo, sfa_hi;  // A scales of this warp's 6 k32 groups (lanes 4 r -> row r, 4 r + 1 -> row r + 8)
  {
    const uint8_t* xsr = (q & 1) ? sm.xs[r1b] : sm.xs[r1a];
    sfa_lo = xsr[6 * kq] | (xsr[6 * kq + 1] << 8) | (xsr[6 * kq + 2] << 16) | (xsr[6 * kq + 3] << 24);
    sfa_hi = xsr[6 * kq + 4] | (xsr[6 * kq + 5] << 8);
  }
  // W2 role: m-tile mt2, column groups cc = 3 cg .. 3 cg + 2 (16 bytes = cols 16 cc .. + 15 and 384 + same)
  const int mt2 = warp & 1, cg = warp >> 1;
  float acc[3][4][4];
#pragma unroll
  for (int b = 0; b < 3; ++b)
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[b][c][i] = 0.f;

  auto w2_step = [&](int c) {
    // ---- W2(c - 1): out[rows of mt2, cols of this warp] += h(c - 1) W2[32 (c - 1) .. +32, :]
    const int p = c - 1;
    const uint8_t(*w2)[W2_ROW] = sm.w2t[p & 1];
    uint32_t af[4];
    ldsm_x4(af, &sm.hq[p & 1][16 * mt2 + (lane & 15)][16 * (lane >> 4)]);
    const uint32_t sfa = (q & 1) ? sm.hs[p & 1][16 * mt2 + g + 8] : sm.hs[p & 1][16 * mt2 + g];
#pragma unroll
    for (int k3 = 0; k3 < 3; ++k3) {
      const int cc = cg * 3 + k3;
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(r0, r1, r2, r3, &w2[lane][(cc ^ (lane & 7)) * 16]);
      const uint32_t ta = prmt(r0, r1, 0x6420u), tb = prmt(r0, r1, 0x7531u);
      const uint32_t tc = prmt(r2, r3, 0x6420u), td = prmt(r2, r3, 0x7531u);
      const uint8_t* s2 = &sm.s2t[p & 1][16 * cc + 2 * g];
      uint32_t sfb = *reinterpret_cast<const uint16_t*>(s2);
      if (packed) sfb = unpack_s2(sfb);
      else sfb |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(s2 + W2_ROW)) << 16;
      mma_mx<0>(acc[k3][0], af, E2_LO(ta), E2_LO(tc), sfa, sfb);  // col 16cc + 2g
      mma_mx<1>(acc[k3][1], af, E2_LO(tb), E2_LO(td), sfa, sfb);  // col 16cc + 2g + 1
      mma_mx<2>(acc[k3][2], af, E2_HI(ta), E2_HI(tc), sfa, sfb);  // col 384 + 16cc + 2g
      mma_mx<3>(acc[k3][3], af, E2_HI(tb), E2_HI(td), sfa, sfb);  // col 384 + 16cc + 2g + 1
    }
  };

  auto w1_part = [&](auto jpc, int c) {
    constexpr int JP = decltype(jpc)::value;
    float dd[2][2][4];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int t = 0; t < 2; ++t) dd[u][t][0] = dd[u][t][1] = dd[u][t][2] = dd[u][t][3] = 0.f;
    const uint8_t(*w1)[32][2][8] = sm.w1t[c & 1];
    const uint8_t* s1 = &sm.s1t[c & 1][0][8 * g + 4 * (c & 1) + 2 * JP];
#ifdef FPF_X4
    FPF_W1_STEP4(0, sfa_lo, 0)
    FPF_W1_STEP4(1, sfa_lo, 2)
    FPF_W1_STEP4(2, sfa_hi, 0)
#else
    FPF_W1_STEP(0)
    FPF_W1_STEP(1)
    FPF_W1_STEP(2)
    FPF_W1_STEP(3)
    FPF_W1_STEP(4)
    FPF_W1_STEP(5)
#endif
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
        sm.red[mt1][JP][kq][t][rh][lane] =
            make_float2(dd[0][t][2 * rh] + dd[1][t][2 * rh], dd[0][t][2 * rh + 1] + dd[1][t][2 * rh + 1]);
  };

  const bool w2_first = kq & 1;
  for (int c = 0; c <= NCH; ++c) {
    cp_wait0();
    __syncthreads();
#ifndef FPF_EXP_NOLOAD
    if (c + 1 < NCH) load_w1(c + 1);
    if (c < NCH) load_w2(c);
#endif
    cp_commit();
#ifndef FPF_EXP_NOW2
    if (w2_first && c >= 1) w2_step(c);
#endif
#ifndef FPF_EXP_NOW1
    if (c < NCH) {
      if (jp)
        w1_part(std::integral_constant<int, 1>{}, c);
      else
        w1_part(std::integral_constant<int, 0>{}, c);
    }
#endif
#ifndef FPF_EXP_NOW2
    if (!w2_first && c >= 1) w2_step(c);
#endif
    __syncthreads();
#ifdef FPF_EXP_NOEPI
    if (false) {
#else
    if (c < NCH) {
#endif
      // ---- K reduction + clamped ReLU^2 (bf16 numerics) + MXFP8 quant of h(c); warp owns rows 2 warp, 2 warp + 1,
      // lane (row half, jp, t, q) holds cols 8 (2 jp + t) + 2 q + (0, 1) of its row
      const int row = 2 * warp + (lane >> 4), li = lane & 15;
      const int pj = li >> 3, pt = (li >> 2) & 1, pq = li & 3;
      const int pm = row >> 4, prh = (row >> 3) & 1, pl = 4 * (row & 7) + pq;
      float2 d = sm.red[pm][pj][0][pt][prh][pl];
#pragma unroll
      for (int k = 1; k < 4; ++k) {
        const float2 o = sm.red[pm][pj][k][pt][prh][pl];
        d.x += o.x;
        d.y += o.y;
      }
      if (gu_dbg != nullptr) {
        const int col = c * NC + 8 * (2 * pj + pt) + 2 * pq;
        const int sl = sm.rows[row];
        if (sl < S)
          *reinterpret_cast<__nv_bfloat162*>(gu_dbg + static_cast<size_t>(sl) * I + col) = __floats2bfloat162_rn(d.x, d.y);
      }
      const float hv0 = relu2_bf16f(d.x, clamp, inv_clamp), hv1 = relu2_bf16f(d.y, clamp, inv_clamp);
      float m = fmaxf(hv0, hv1);
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      uint32_t e8;
      const float inv = mx_scale(m, e8);
      *reinterpret_cast<uint16_t*>(&sm.hq[c & 1][row][16 * pj + 4 * pq + 2 * pt]) = e4m3x2(hv0 * inv, hv1 * inv);
      if (li == 0) sm.hs[c & 1][row] = static_cast<uint8_t>(e8);
    }
  }

  // ---- epilogue: cols (16 cc + 4 q + 0..3) and 384 + same, rows g / g + 8 of m-tile mt2
  const int s0 = sm.rows[16 * mt2 + g], s1 = sm.rows[16 * mt2 + g + 8];
#pragma unroll
  for (int k3 = 0; k3 < 3; ++k3) {
    const int col = 16 * (cg * 3 + k3) + 4 * q;
    const float(*a)[4] = acc[k3];
    if (s0 < S) {
      __nv_bfloat16* o = out + static_cast<size_t>(s0) * ldo;
      __nv_bfloat162 lo0 = __floats2bfloat162_rn(a[0][0], a[1][0]), lo1 = __floats2bfloat162_rn(a[0][1], a[1][1]);
      __nv_bfloat162 hi0 = __floats2bfloat162_rn(a[2][0], a[3][0]), hi1 = __floats2bfloat162_rn(a[2][1], a[3][1]);
      uint2 vl, vh;
      vl.x = *reinterpret_cast<uint32_t*>(&lo0); vl.y = *reinterpret_cast<uint32_t*>(&lo1);
      vh.x = *reinterpret_cast<uint32_t*>(&hi0); vh.y = *reinterpret_cast<uint32_t*>(&hi1);
      *reinterpret_cast<uint2*>(o + col) = vl;
      *reinterpret_cast<uint2*>(o + W2_ROW + col) = vh;
    }
    if (s1 < S) {
      __nv_bfloat16* o = out + static_cast<size_t>(s1) * ldo;
      __nv_bfloat162 lo0 = __floats2bfloat162_rn(a[0][2], a[1][2]), lo1 = __floats2bfloat162_rn(a[0][3], a[1][3]);
      __nv_bfloat162 hi0 = __floats2bfloat162_rn(a[2][2], a[3][2]), hi1 = __floats2bfloat162_rn(a[2][3], a[3][3]);
      uint2 vl, vh;
      vl.x = *reinterpret_cast<uint32_t*>(&lo0); vl.y = *reinterpret_cast<uint32_t*>(&lo1);
      vh.x = *reinterpret_cast<uint32_t*>(&hi0); vh.y = *reinterpret_cast<uint32_t*>(&hi1);
      *reinterpret_cast<uint2*>(o + col) = vl;
      *reinterpret_cast<uint2*>(o + W2_ROW + col) = vh;
    }
  }
}

}  // namespace

extern "C" {

#ifdef FPF_X4
int fpf_version() { return 4; }
#else
int fpf_version() { return 1; }
#endif
int fpf_abi() { return 2; }  // counts changes of the launch signature
int fpf_bm() { return BM; }

int fpf_launch(const void* x, int ldx, int topk, const void* sorted_ids, const void* expert_ids, const void* ntp,
               const void* W1, const void* S1, const void* W2, const void* S2, int packed, void* out, int ldo, int S,
               float clamp, int nblocks, void* gu_dbg, void* stream) {
  if (nblocks <= 0) return 0;
  if (ldx % 8 != 0 || ldo % 4 != 0) return 1;
  static bool attr = false;
  const int smem = static_cast<int>(sizeof(Smem));
  if (!attr) {
    if (cudaFuncSetAttribute(fpf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
      return 3;
    attr = true;
  }
  fpf_kernel<<<nblocks, NT, smem, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x), ldx, topk, static_cast<const int*>(sorted_ids),
      static_cast<const int*>(expert_ids), static_cast<const int*>(ntp), static_cast<const uint32_t*>(W1),
      static_cast<const uint8_t*>(S1), static_cast<const uint8_t*>(W2), static_cast<const uint8_t*>(S2),
      static_cast<__nv_bfloat16*>(out), ldo, S, clamp, 1.f / clamp, static_cast<__nv_bfloat16*>(gu_dbg), packed);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

int fpf_smem() { return static_cast<int>(sizeof(Smem)); }

}  // extern "C"
