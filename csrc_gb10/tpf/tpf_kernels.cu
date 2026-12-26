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

constexpr int A_CHUNK = 8 << 20;  // bytes of the input per chunk of TileOrder; 4 .. 12 MB take the same time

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
  if (p.kb0 % (SB * GS<FP4>) != 0 || p.KB % (SB * NST) != 0 || N % 8 != 0) return 1;
  constexpr int STEP = BM - Epi::HALO;
  const int row_bytes = p.KB + p.KB / (FP4 ? 8 : 32);
  const TileOrder order{(rows + STEP - 1) / STEP, (N + BN - 1) / BN, max(1, A_CHUNK / (STEP * row_bytes))};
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

// out: BF16, or FP32 with fp32_out; N may be less than the weight tiles have. ts / gs: FP4 row factors and 1 / global
// scale; a1 .. kb1: a second GEMM of the same N whose result is added (kb1 0: none)
int tpf_gemm_plain(int fp4, const void* a0, const void* as0, const void* b0, int kb0, const void* ts, float gs, int rows,
                   int N, const void* a1, const void* as1, const void* b1, int kb1,
                   void* out, long long ldo, int fp32_out, void* stream) {
  const Operands p = operands({a0, as0, b0, kb0}, {a1, as1, b1, kb1}, ts, gs);
  if (fp32_out) {
    const EpiFp32 e{{}, static_cast<float*>(out), ldo, rows, N};
    return fp4 ? launch<true>(p, rows, N, e, stream) : launch<false>(p, rows, N, e, stream);
  }
  const EpiPlain e{{}, static_cast<__nv_bfloat16*>(out), ldo, rows, N};
  return fp4 ? launch<true>(p, rows, N, e, stream) : launch<false>(p, rows, N, e, stream);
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

// The wide-residual pass (tpf_wide.cuh). u0 .. forget0: the deferred write (write 3); reads: weight, normed, its row
// stride, q, scales, token scales; r*_mode 0 / 2 / 3.
int tpf_wide(const void* st, long long st_bytes, const void* u0, long long ld0, const void* wl0, const void* rl0,
             float forget0, const void* u, long long ld, const void* ux, long long ldx, const void* wl, const void* rl,
             float forget, void* out, const void* read1, const void* w1, void* n1, long long ldn1, void* q1, void* s1,
             void* t1, float eps1, int mode1, int store1, const void* read2, const void* w2, void* n2, long long ldn2,
             void* q2, void* s2, void* t2, float eps2, int mode2, int store2, int rows, int write, int s8_in, int s8_out,
             void* stream) {
  using bf = __nv_bfloat16;
  WidePrm p;
  p.st = static_cast<const uint8_t*>(st); p.st_bytes = st_bytes;
  p.u0 = static_cast<const bf*>(u0); p.ld0 = ld0;
  p.u = static_cast<const bf*>(u); p.ld = ld;
  p.ux = static_cast<const bf*>(ux); p.ldx = ldx;
  p.out = static_cast<bf*>(out);
  p.wl0 = static_cast<const float*>(wl0); p.rl0 = static_cast<const float*>(rl0);
  p.wl = static_cast<const float*>(wl); p.rl = static_cast<const float*>(rl);
  p.forget0 = forget0; p.forget = forget;
  p.read_logit[0] = static_cast<const float*>(read1); p.read_logit[1] = static_cast<const float*>(read2);
  p.r[0] = {static_cast<const bf*>(w1), static_cast<bf*>(n1), ldn1, static_cast<uint8_t*>(q1), static_cast<uint8_t*>(s1),
            static_cast<float*>(t1), eps1, mode1, store1};
  p.r[1] = {static_cast<const bf*>(w2), static_cast<bf*>(n2), ldn2, static_cast<uint8_t*>(q2), static_cast<uint8_t*>(s2),
            static_cast<float*>(t2), eps2, mode2, store2};
  p.rows = rows;
  if (rows <= 0) return 0;
  return launch_wide(p, write, read2 != nullptr, s8_in, s8_out, static_cast<cudaStream_t>(stream));
}

}  // extern "C"
