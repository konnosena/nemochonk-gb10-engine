// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Shared by the fused routed-expert prefill kernels fpf7 (64 slots per block) and fpf7w (128): primitives, number
// formats and launch arguments.
//
// The k order inside a 32-k group is v6's: nibble i of lane q's word <-> k = 8 r + 2 q + o, (r, o) = (0,0) (1,0)
// (0,1) (1,1) (2,0) (3,0) (2,1) (3,1). A 16-value scale group of the MMA (lanes q = 0, 1 or q = 2, 3) is therefore
// { k : k mod 8 < 4 } or { k : k mod 8 >= 4 } of the 32-k group.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#ifdef FPF7_WATCHDOG
extern "C" __device__ void __assertfail(const char*, const char*, unsigned, const char*, size_t);
#endif

namespace {

constexpr int H = 768;
constexpr int I = 4096;
constexpr int NC = 64;
constexpr int NCH = I / NC;       // 64 chunks of 64 intermediate neurons
constexpr int SMEM_MAX = 101376;  // sm_12x limit per block

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(unsigned long long* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
#ifndef FPF7_WATCHDOG
__device__ __forceinline__ void mbar_wait(unsigned long long* b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(b)),
      "r"(parity)
      : "memory");
}
#else
// a wait of more than 2^32 cycles stops the kernel; the message names the block, the thread and the line of the wait
__device__ __forceinline__ void mbar_wait(unsigned long long* b, uint32_t parity, const char* file = __builtin_FILE(),
                                         int line = __builtin_LINE()) {
  const long long t0 = clock64();
  int done;
  do {
    asm volatile(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.b32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(smem_u32(b)), "r"(parity)
        : "memory");
    if (!done && clock64() - t0 > 1ll << 32) __assertfail("mbarrier wait", file, line, "fpf7", 1);
  } while (!done);
}
#endif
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

struct Args {
  const uint8_t *xq, *xs;
  const float* rs;
  const int *sorted_ids, *expert_ids, *ntp;
  const uint8_t *w1, *s1, *w2, *s2;
  const float* tw;
  __nv_bfloat16* out;
  int* lock;              // fpf7: [nslots] scratch slots in use; fpf7w: the block counter
  uint8_t* scratch;       // [nslots] h of one block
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

size_t lock_bytes(int nslots) { return (static_cast<size_t>(nslots) * 4 + 255) & ~static_cast<size_t>(255); }

// smax1 / smax2: largest E8M0 byte of the layer's W1 / W2 scales (<= 127)
int set_args(Args& a, int variant, const void* xq, const void* xs, const void* rs, int topk, const void* sorted_ids,
             const void* expert_ids, const void* ntp, const void* W1, const void* S1, const void* W2, const void* S2,
             int packed, int smax1, int smax2, const void* topk_weights, void* out, int ldo, int S, float clamp,
             int pf1, int pf2, void* scratch, int nslots) {
  if (ldo % 4 != 0 || smax1 > 127 || smax2 > 127 || smax1 < 16 || smax2 < 16) return 1;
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
  return 0;
}

}  // namespace
