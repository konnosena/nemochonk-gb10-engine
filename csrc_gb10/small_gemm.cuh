// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
//
// Fragments of mma m16n8k16 for GEMMs of few rows: BF16 inputs and 4-bit weights as FP16.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ uint32_t bits(half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }

__device__ __forceinline__ void mma(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// The lane's part of the A fragment for 16 rows from `row` and 16 columns from `col` of x: BF16 [rows, K], `stride` in
// pairs of values. Missing rows are 0.
__device__ __forceinline__ uint4 a_fragment(const uint32_t* x, size_t stride, int rows, int row, int col, int lane) {
  uint32_t v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int r = row + (lane >> 2) + 8 * (j & 1), c = col / 2 + 4 * (j >> 1) + (lane & 3);
    const uint32_t b = r < rows ? x[r * stride + c] : 0u;
    v[j] = bits(__floats2half2_rn(__uint_as_float(b << 16), __uint_as_float(b & 0xffff0000u)));
  }
  return make_uint4(v[0], v[1], v[2], v[3]);
}

// The scale of the low byte, twice: its sign, then bits 13 .. 7 of an FP16 below 2.
__device__ __forceinline__ uint32_t scale_of(uint32_t byte) {
  return (byte & 0x7fu) * 0x00800080u | ((byte >> 7) & 1u) * 0x80008000u;
}

// 8 codes of 2 blocks of 16 columns -> the B fragments (code - 8) / 16 * scale; scale: the FP16 twice.
__device__ __forceinline__ void b_fragments(uint32_t codes, uint32_t scale, uint32_t (&b)[4]) {
  const half2 zero = __hmul2(as_half2(scale), __float2half2_rn(-1.5f));
#pragma unroll
  for (int i = 0; i < 4; ++i) {  // 1 + nibble / 16 as FP16
    const uint32_t f = ((i < 2 ? codes << (6 - 4 * i) : codes >> (4 * i - 6)) & 0x03C003C0u) | 0x3C003C00u;
    b[i] = bits(__hfma2(as_half2(f), as_half2(scale), zero));
  }
}
