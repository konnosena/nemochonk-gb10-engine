// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Prefill-trunk GEMMs with fused epilogues (tpf_gemm.cuh); host side in trunk_fused.py.
#include "tpf_gemm.cuh"
#include "tpf_wide.cuh"

namespace {
using namespace tpf;

template <bool FP4, class Epi>
__global__ void __launch_bounds__(NT, 1) tpf_gemm_kernel(const Operands p, const TileOrder order, int rows, const Epi epi) {
  extern __shared__ __align__(128) uint8_t raw[];
  gemm_loop<FP4>(*reinterpret_cast<SmemGemm*>(raw), p, order, rows, epi);
}

// new conv states after a fused GDP prefill: slot i <- token len - 3 + i, from the raw tail rows, or for a token before
// the prefill from the old state (has) / zero
__global__ void tpf_conv_state_kernel(const __nv_bfloat16* tail, __nv_bfloat16* cs, long long cs_row, long long cs_dim,
                                      long long cs_tok, const int* sidx, const uint8_t* has, const int* cu, int dim) {
  const int n = blockIdx.x;
  const long long row = sidx[n];
  const int len = cu[n + 1] - cu[n];
  if (row < 0 || len <= 0) return;
  for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < dim; c += gridDim.y * blockDim.x) {
    __nv_bfloat16* s = cs + row * cs_row + c * cs_dim;
    __nv_bfloat16 v[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int src = len - 3 + i;
      v[i] = src >= 0 ? tail[(3ll * n + i) * dim + c] : has[n] ? s[(3 + src) * cs_tok] : __float2bfloat16(0.f);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) s[i * cs_tok] = v[i];
  }
}

// Rows of tiles per chunk of TileOrder. Weights that stay in L2 are best read by few SMs at a time (3 .. 6 rows of tiles
// take the same time); for larger ones the chunk of the input stays there, 8 MB of it.
int chunk_tiles(int step, int row_bytes, long long weight_bytes) {
  constexpr int MB = 1 << 20;
  return weight_bytes <= 8 * MB ? 5 : max(1, 8 * MB / (step * row_bytes));
}

int num_sms() {
  int dev = 0, n = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  return n;
}

template <bool FP4, class Epi>
int launch(const Operands& p, int rows, int N, const Epi& epi, void* stream) {
  static bool attr = false;
  static int sms = 0;
  const int smem = static_cast<int>(sizeof(SmemGemm));
  auto k = tpf_gemm_kernel<FP4, Epi>;
  if (!attr) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return 3;
    sms = num_sms();
    attr = true;
  }
  if (p.kb0 % (SB * GS<FP4>) != 0 || p.KB % SB != 0 || N % 8 != 0) return 1;
  constexpr int STEP = BM - Epi::HALO;
  const int row_bytes = p.KB + p.KB / (FP4 ? 8 : 32);
  const TileOrder order{(rows + STEP - 1) / STEP, (N + BN - 1) / BN,
                        chunk_tiles(STEP, row_bytes, static_cast<long long>(p.KB / SB) * LD * N)};
  const int tiles = order.NM * order.NN;
  if (tiles <= 0) return 0;
  k<<<min(tiles, sms), NT, smem, static_cast<cudaStream_t>(stream)>>>(p, order, rows, epi);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

// One k segment of a GEMM: input rows and scales, weight tiles, k bytes per row.
struct Segment {
  const void *a, *as, *b;
  int kb;
};

Operands operands(const Segment& s0, const Segment& s1, const void* ts, float gs) {
  Operands p;
  const Segment* s[2] = {&s0, &s1};
  for (int i = 0; i < 2; ++i) {
    p.a[i] = static_cast<const uint8_t*>(s[i]->a);
    p.as[i] = static_cast<const uint8_t*>(s[i]->as);
    p.b[i] = static_cast<const uint8_t*>(s[i]->b);
  }
  p.kb0 = s0.kb;
  p.KB = s0.kb + s1.kb;
  p.ts = static_cast<const float*>(ts);
  p.gs = gs;
  return p;
}
}  // namespace

extern "C" {

int tpf_smem() { return static_cast<int>(sizeof(SmemGemm)); }

// out: 0 BF16, 1 FP32, 2 INT8 rows (N a multiple of 128); N may be less than the weight tiles have. ts / gs: FP4 row factors and 1 / global
// scale; a1 .. kb1: a second GEMM of the same N whose result is added (kb1 0: none)
int tpf_gemm_plain(int fp4, const void* a0, const void* as0, const void* b0, int kb0, const void* ts, float gs, int rows,
                   int N, const void* a1, const void* as1, const void* b1, int kb1,
                   void* out, long long ldo, int format, void* stream) {
  const Operands p = operands({a0, as0, b0, kb0}, {a1, as1, b1, kb1}, ts, gs);
  if (format == 2) {
    const EpiS8 e{{}, static_cast<__nv_bfloat16*>(out), ldo, rows, N};
    if (N % BN != 0) return 1;
    return fp4 ? launch<true>(p, rows, N, e, stream) : launch<false>(p, rows, N, e, stream);
  }
  if (format == 1) {
    const EpiFp32 e{{}, static_cast<float*>(out), ldo, rows, N};
    return fp4 ? launch<true>(p, rows, N, e, stream) : launch<false>(p, rows, N, e, stream);
  }
  const EpiPlain e{{}, static_cast<__nv_bfloat16*>(out), ldo, rows, N};
  return fp4 ? launch<true>(p, rows, N, e, stream) : launch<false>(p, rows, N, e, stream);
}

// two GEMMs of one MXFP8 input whose weight tiles lie behind each other: N0 BF16 columns to out0, the other N - N0 in FP32
// to out1
int tpf_gemm_split(const void* a, const void* as, const void* b, int KB, int rows, int N, int N0, void* out0, void* out1,
                   void* stream) {
  if (N0 % BN != 0) return 1;
  EpiSplit e;
  e.first = EpiPlain{{}, static_cast<__nv_bfloat16*>(out0), N0, rows, N0};
  e.second = EpiFp32{{}, static_cast<float*>(out1), N - N0, rows, N - N0};
  return launch<false>(operands({a, as, b, KB}, {}, nullptr, 1.f), rows, N, e, stream);
}

int tpf_gemm_relu2(int fp4, const void* a0, const void* as0, const void* b, int KB, const void* ts, float gs, int rows,
                   int N, void* q, void* qs, float clamp, void* stream) {
  const Operands p = operands({a0, as0, b, KB}, {}, ts, gs);
  const EpiRelu2Mx8 e{{}, static_cast<uint8_t*>(q), static_cast<uint8_t*>(qs), N, rows, clamp, 1.f / clamp};
  return fp4 ? launch<true>(p, rows, N, e, stream) : launch<false>(p, rows, N, e, stream);
}

int tpf_gemm_gdp(int fp4, const void* a0, const void* as0, const void* b, int KB, const void* ts, float gs,
                 int rows, int N, void* out, long long ldo, int nqk, int nqkv, const void* w, long long sw, const void* cs,
                 long long cs_row, long long cs_dim, long long cs_tok, const void* sidx, const void* has, const void* cu,
                 int nseq, const void* ckoff, void* tail, void* cktail, float eps, void* stream) {
  const Operands p = operands({a0, as0, b, KB}, {}, ts, gs);
  EpiGdp e;
  e.out = static_cast<__nv_bfloat16*>(out);
  e.ldo = ldo;
  e.rows = rows;
  e.NQK = nqk;
  e.NQKV = nqkv;
  e.w = static_cast<const __nv_bfloat16*>(w);
  e.sw = sw;
  e.cs = static_cast<const __nv_bfloat16*>(cs);
  e.cs_row = cs_row;
  e.cs_dim = cs_dim;
  e.cs_tok = cs_tok;
  e.sidx = static_cast<const int*>(sidx);
  e.has = static_cast<const uint8_t*>(has);
  e.cu = static_cast<const int*>(cu);
  e.nseq = nseq;
  e.ckoff = static_cast<const int*>(ckoff);
  e.tail = static_cast<__nv_bfloat16*>(tail);
  e.cktail = static_cast<__nv_bfloat16*>(cktail);
  e.eps = eps;
  return fp4 ? launch<true>(p, rows, N, e, stream) : launch<false>(p, rows, N, e, stream);
}

int tpf_conv_state(const void* tail, void* cs, long long cs_row, long long cs_dim, long long cs_tok, const void* sidx,
                   const void* has, const void* cu, int nseq, int dim, void* stream) {
  tpf_conv_state_kernel<<<dim3(nseq, (dim + 1023) / 1024), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(tail), static_cast<__nv_bfloat16*>(cs), cs_row, cs_dim, cs_tok,
      static_cast<const int*>(sidx), static_cast<const uint8_t*>(has), static_cast<const int*>(cu), dim);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

// The wide-residual pass; the descriptors of tpf_wide.cuh come from ctypes. in: 0 BF16, 1 INT8 streams, 2 their premix.
int tpf_wide(const WidePrm* p, int write, int read2, int in, int s8_out, void* stream) {
  return p->rows <= 0 ? 0 : launch_wide(*p, write, read2, in, s8_out, static_cast<cudaStream_t>(stream));
}

}  // extern "C"
