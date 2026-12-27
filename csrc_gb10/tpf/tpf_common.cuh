// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Shared pieces of the prefill-trunk kernels: mbarrier / cp.async helpers, block-scaled mma.sync wrappers and the
// persistent W8A8 / W4A4 GEMM loop (tpf_gemm.cuh).
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace tpf {

using u64 = unsigned long long;

__device__ __forceinline__ uint32_t su(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void mbar_init(u64* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su(b)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" ::"r"(su(b)),
      "r"(parity)
      : "memory");
}
// between the blocks of a cluster: a value to / an arrival at the same address in block `rank`, and the wait for them
__device__ __forceinline__ void store_at(float* p, uint32_t rank, float v) {
  asm volatile("{\n.reg .b32 a;\nmapa.shared::cluster.u32 a, %0, %1;\nst.shared::cluster.f32 [a], %2;\n}\n" ::"r"(su(p)),
               "r"(rank), "f"(v)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_at(u64* b, uint32_t rank) {
  asm volatile(
      "{\n.reg .b32 a;\nmapa.shared::cluster.u32 a, %0, %1;\n"
      "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n}\n" ::"r"(su(b)),
      "r"(rank)
      : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(u64* b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" ::"r"(su(b)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// E8M0 scale of values up to am in e4m3, and its inverse
__device__ __forceinline__ uint32_t mx8_scale(float am, float& inv) {
  const uint32_t e8 = (__float_as_uint(fmaxf(am * (1.f / 448.f), 1e-30f)) + 0x7FFFFFu) >> 23;
  inv = __uint_as_float((254u - e8) << 23);
  return e8;
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}

// d += A[16 rows, 32 bytes of k] B[8 cols, 32 bytes of k]^T with block scales.
// FP4: 64 e2m1 per 32 bytes, 4 e4m3 scales per operand row (all bytes of sfa / sfb). FP8: 32 e4m3, one E8M0 scale
// (byte BID). The scale of row r / column n is taken from lane 4 r + 2 TA (+ 1 for the second 8 rows) / 4 n + TB.
template <bool FP4, int BID, int TA, int TB>
__device__ __forceinline__ void mma_bs(float* d, const uint32_t* a, const uint32_t* b, uint32_t sfa, uint32_t sfb) {
  if constexpr (FP4) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0, %12}, {%11}, {0, %13};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb), "n"(TA), "n"(TB));
  } else {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%14, %12}, {%11}, {%14, %13};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb), "n"(TA), "n"(TB),
          "n"(BID));
  }
}

__device__ __forceinline__ float bf2f(uint32_t u16) { return __uint_as_float(u16 << 16); }
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcpa(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rsqrta(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %2, %1;\nmov.b16 %0, t;\n}\n" : "=h"(r) : "f"(lo), "f"(hi));
  return r;
}
// int8 byte i of w -> float (exact): 2^23 + (b ^ 0x80) as a float, minus 2^23 + 128
template <int I>
__device__ __forceinline__ float s8f(uint32_t w_x80) {
  return __fsub_rn(__uint_as_float(prmt(w_x80, 0x4B000000u, 0x7650u | I)), 8388736.f);
}

__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {  // 2 e2m1 codes in the low byte
  uint32_t r;
  asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u32.u8 %0, t;\n}\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
// 4 floats x inv, |v| <= 127, to INT8: the low byte of 1.5 2^23 + v is round(v) in two's complement
__device__ __forceinline__ uint32_t s8x4(const float* y, float inv) {
  uint32_t b[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) b[e] = __float_as_uint(__fmaf_rn(y[e], inv, 12582912.f));
  return prmt(prmt(b[0], b[1], 0x0040u), prmt(b[2], b[3], 0x0040u), 0x5410u);
}
__device__ __forceinline__ void unpack4_s8(float* x, uint32_t w) {
  w ^= 0x80808080u;
  x[0] = s8f<0>(w); x[1] = s8f<1>(w); x[2] = s8f<2>(w); x[3] = s8f<3>(w);
}
__device__ __forceinline__ void unpack8(float (&x)[8], const uint4& v) {
  x[0] = bf_lo(v.x); x[1] = bf_hi(v.x); x[2] = bf_lo(v.y); x[3] = bf_hi(v.y);
  x[4] = bf_lo(v.z); x[5] = bf_hi(v.z); x[6] = bf_lo(v.w); x[7] = bf_hi(v.w);
}
__device__ __forceinline__ uint4 pack8(const float (&x)[8]) {
  return make_uint4(pack2(x[0], x[1]), pack2(x[2], x[3]), pack2(x[4], x[5]), pack2(x[6], x[7]));
}
// 8 of the n values of an INT8 row (the values, then n / 32 BF16 scales); called by the whole warp, stores where `on`
__device__ __forceinline__ void store_s8(uint8_t* row, int n, int col, const float (&x)[8], bool on = true) {
  float am = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(x[e]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  // one BF16 ulp up, so |x / scale| <= 127
  const __nv_bfloat16 c = __float2bfloat16(am * ((1.f + 0x1p-8f) / 127.f));
  const float cf = __bfloat162float(c), inv = cf > 0.f ? __frcp_rn(cf) : 0.f;
  if (!on) return;
  *reinterpret_cast<uint2*>(row + col) = make_uint2(s8x4(x, inv), s8x4(x + 4, inv));
  if (col % 32 == 0) reinterpret_cast<__nv_bfloat16*>(row + n)[col / 32] = c;
}

}  // namespace tpf
