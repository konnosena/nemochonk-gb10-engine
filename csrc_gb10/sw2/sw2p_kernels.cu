// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// round 4: tensor-core prefill W2 (routed experts) with k-compaction.
//
// out[slot, :] = h[slot, :] @ W2[e] for the BM slots of one moe_align block (all N = 768 columns),
// h = bf16(relu(bf16(c * tanh(x / c)))^2) formed from the W13 output x in the kernel (same ops as
// mlp._clamped_relu2_bf16_exact_kernel / the Triton SW2_FUSE_RELU2 path).
//
// In prefill ~95% of h is exactly zero and, per align block of 16-32 slots, only ~30-40% of the
// 4096 intermediate neurons k are nonzero in any slot of the block. The kernel builds, per chunk of
// 256 k, the ordered list of k that are nonzero in some slot of the block, packs those h columns,
// streams only those W2 rows (cp.async) and runs BF16 mma.sync on the packed k. Skipped terms are
// exact zeros, so the result equals the dense product up to fp32 summation order.
//
// Layout (same as sw2_kernels.cu, k-major MXFP4, checkpoint bytes re-ordered):
//   W  : uint8 [E, K, N/2]   byte j of row k: low nibble = column j, high nibble = column j + N/2
//   Sc : uint8 [E, K/32, N]  E8M0 block scale of (k-group, column)
// Dequant: e2m1 nibble -> bf16 bits (sign << 12 | em << 6) is code * 2^-126 (code 0.5 lands on a bf16
// subnormal), times bf16 2^(s - 1) gives code * 2^(s - 127) exactly; valid for scale bytes s <= 128
// (checked by the caller at load time).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int N = 768;
constexpr int HALF = N / 2;     // bytes per W row
constexpr int K = 4096;
constexpr int KC = 256;         // k per chunk = threads
constexpr int NT = 256;
constexpr int NW = NT / 32;
constexpr int RAW_ST = 3;
constexpr int RAW_LD = HALF + 16;   // 400 B rows (bank spread)
constexpr int HC_LD = KC + 8;       // bf16 per packed-h row (528 B)
constexpr int BT_LD = N + 8;        // bf16 per dequant row (1552 B)
constexpr int SC_G = KC / 32;       // scale groups per chunk

template <int BM>
struct __align__(16) Smem {
  __nv_bfloat16 hc[BM][HC_LD];
  __nv_bfloat16 bt[2][16][BT_LD];
  uint8_t raw[RAW_ST][16][RAW_LD];
  uint8_t sc[SC_G][N];
  int16_t kidx[KC];
  int rows[BM];
  int wsum[NW];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NPEND>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(NPEND));
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                        const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                          const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

// two e2m1 codes at bits [3:0] and [19:16] -> bf16x2 bits of code * 2^-126
__device__ __forceinline__ uint32_t e2m1x2_bf16(uint32_t x) {
  return ((x << 6) & 0x01C001C0u) | ((x << 12) & 0x80008000u);
}
// two E8M0 bytes at bits [7:0] and [23:16] -> bf16x2 of 2^(s - 1)
__device__ __forceinline__ uint32_t e8m0x2_bf16(uint32_t s) { return (s + 0x007E007Eu) << 7; }

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),
                             *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint16_t relu2_bf16(uint16_t xb, float clamp, float inv_clamp) {
  float x = __uint_as_float(static_cast<uint32_t>(xb) << 16);
  float c = __bfloat162float(__float2bfloat16_rn(clamp * tanhf(x * inv_clamp)));
  float r = (c != c) ? c : fmaxf(c, 0.f);
  __nv_bfloat16 h = __float2bfloat16_rn(r * r);
  return *reinterpret_cast<uint16_t*>(&h);
}

template <int BM>
__global__ void __launch_bounds__(NT, 1)
    sw2p_kernel(const uint16_t* __restrict__ gu, int ldh, const int* __restrict__ sorted_ids,
                const int* __restrict__ expert_ids, const int* __restrict__ ntp,
                const uint8_t* __restrict__ W, const uint8_t* __restrict__ Sc,
                __nv_bfloat16* __restrict__ out, int ldo, int S, float clamp, float inv_clamp) {
  constexpr int MT = BM / 16;
  extern __shared__ __align__(128) uint8_t smem_buf[];
  Smem<BM>& sm = *reinterpret_cast<Smem<BM>*>(smem_buf);
  const int blk = blockIdx.x;
  if (blk * BM >= __ldg(ntp)) return;
  const int e = __ldg(expert_ids + blk);
  if (e < 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < BM) sm.rows[tid] = __ldg(sorted_ids + blk * BM + tid);
  __syncthreads();

  const uint8_t* We = W + static_cast<size_t>(e) * K * HALF;
  const uint8_t* Se = Sc + static_cast<size_t>(e) * (K / 32) * N;

  uint16_t v[BM];
#pragma unroll
  for (int r = 0; r < BM; ++r) {
    int row = sm.rows[r];
    v[r] = row < S ? __ldg(gu + static_cast<size_t>(row) * ldh + tid) : uint16_t(0);
  }

  float acc[MT][12][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < 12; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;

  const int dq_r = tid >> 4, dq_j = tid & 15;
  for (int k0 = 0; k0 < K; k0 += KC) {
    // ---- phase A: relu^2, active list, packed h
    uint16_t h[BM];
    bool a = false;
#pragma unroll
    for (int r = 0; r < BM; ++r) {
      h[r] = relu2_bf16(v[r], clamp, inv_clamp);
      a |= (h[r] & 0x7fff) != 0;
    }
    const unsigned bal = __ballot_sync(0xffffffffu, a);
    if (lane == 0) sm.wsum[warp] = __popc(bal);
    if (k0 + KC < K) {
#pragma unroll
      for (int r = 0; r < BM; ++r) {
        int row = sm.rows[r];
        v[r] = row < S ? __ldg(gu + static_cast<size_t>(row) * ldh + k0 + KC + tid) : uint16_t(0);
      }
    }
    {
      const uint8_t* src = Se + static_cast<size_t>(k0 / 32) * N;
      for (int i = tid; i < SC_G * N / 16; i += NT)
        cp_async16(&sm.sc[0][0] + i * 16, src + i * 16);
      cp_commit();
    }
    __syncthreads();
    int off = 0, tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      int c = sm.wsum[w];
      off += (w < warp) ? c : 0;
      tot += c;
    }
    if (a) {
      const int pos = off + __popc(bal & ((1u << lane) - 1u));
      sm.kidx[pos] = static_cast<int16_t>(tid);
#pragma unroll
      for (int r = 0; r < BM; ++r) reinterpret_cast<uint16_t*>(sm.hc[r])[pos] = h[r];
    }
    const int npad = (tot + 15) & ~15;
    if (tid < npad - tot) {
      sm.kidx[tot + tid] = -1;
#pragma unroll
      for (int r = 0; r < BM; ++r) reinterpret_cast<uint16_t*>(sm.hc[r])[tot + tid] = 0;
    }
    __syncthreads();
    const int nsteps = npad >> 4;

    auto load_raw = [&](int s) {
      if (s < nsteps) {
        uint8_t(*dst)[RAW_LD] = sm.raw[s % RAW_ST];
        for (int i = tid; i < 16 * (HALF / 16); i += NT) {
          const int r = i / (HALF / 16), ch = i % (HALF / 16);
          const int k = sm.kidx[s * 16 + r];
          if (k >= 0) cp_async16(&dst[r][ch * 16], We + static_cast<size_t>(k0 + k) * HALF + ch * 16);
        }
      }
      cp_commit();
    };
    load_raw(0);
    load_raw(1);
    for (int s = 0; s <= nsteps; ++s) {
      cp_wait<1>();
      __syncthreads();
      if (s < nsteps) {
        // ---- dequant step s -> bt[s & 1]
        const int k = sm.kidx[s * 16 + dq_r];
        __nv_bfloat16* brow = sm.bt[s & 1][dq_r];
        if (k < 0) {
#pragma unroll
          for (int i = 0; i < 6; ++i) {
            const int q4 = dq_j + 16 * i;
            *reinterpret_cast<uint2*>(brow + 4 * q4) = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(brow + HALF + 4 * q4) = make_uint2(0, 0);
          }
        } else {
          const uint8_t* rraw = sm.raw[s % RAW_ST][dq_r];
          const uint8_t* srow = sm.sc[k >> 5];
#pragma unroll
          for (int i = 0; i < 6; ++i) {
            const int q4 = dq_j + 16 * i;
            const uint32_t w = *reinterpret_cast<const uint32_t*>(rraw + 4 * q4);
            const uint32_t sl = *reinterpret_cast<const uint32_t*>(srow + 4 * q4);
            const uint32_t sh = *reinterpret_cast<const uint32_t*>(srow + HALF + 4 * q4);
            const uint32_t x01 = prmt(w, 0, 0x4140), x23 = prmt(w, 0, 0x4342);
            uint2 lo, hi;
            lo.x = hmul2(e2m1x2_bf16(x01), e8m0x2_bf16(prmt(sl, 0, 0x4140)));
            lo.y = hmul2(e2m1x2_bf16(x23), e8m0x2_bf16(prmt(sl, 0, 0x4342)));
            hi.x = hmul2(e2m1x2_bf16(x01 >> 4), e8m0x2_bf16(prmt(sh, 0, 0x4140)));
            hi.y = hmul2(e2m1x2_bf16(x23 >> 4), e8m0x2_bf16(prmt(sh, 0, 0x4342)));
            *reinterpret_cast<uint2*>(brow + 4 * q4) = lo;
            *reinterpret_cast<uint2*>(brow + HALF + 4 * q4) = hi;
          }
        }
      }
      load_raw(s + 2);
      if (s >= 1) {
        // ---- MMA step s - 1 from bt[(s - 1) & 1]
        const int p = s - 1;
        uint32_t af[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                  &sm.hc[mt * 16 + (lane & 15)][p * 16 + (lane >> 4) * 8]);
        const __nv_bfloat16(*bt)[BT_LD] = sm.bt[p & 1];
#pragma unroll
        for (int np = 0; np < 6; ++np) {
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(b0, b1, b2, b3,
                    &bt[(lane & 7) + ((lane >> 3) & 1) * 8][warp * 96 + np * 16 + (lane >> 4) * 8]);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(acc[mt][2 * np], af[mt], b0, b1);
            mma_bf16(acc[mt][2 * np + 1], af[mt], b2, b3);
          }
        }
      }
    }
    __syncthreads();
  }
  cp_wait<0>();

  // ---- epilogue
  const int g = lane >> 2, q = lane & 3;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = mt * 16 + g;
    const int s0 = sm.rows[r0], s1 = sm.rows[r0 + 8];
#pragma unroll
    for (int nt = 0; nt < 12; ++nt) {
      const int col = warp * 96 + nt * 8 + 2 * q;
      if (s0 < S)
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(s0) * ldo + col) =
            __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
      if (s1 < S)
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(s1) * ldo + col) =
            __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
    }
  }
}

__global__ void relu2_test_kernel(const uint16_t* x, uint16_t* h, int n, float clamp, float inv_clamp) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] = relu2_bf16(x[i], clamp, inv_clamp);
}

template <int BM>
int launch(const void* gu, int ldh, const void* sid, const void* eid, const void* ntp, const void* W,
           const void* Sc, void* out, int ldo, int S, float clamp, int nblocks, cudaStream_t st) {
  static bool attr = false;
  const int smem = static_cast<int>(sizeof(Smem<BM>));
  if (!attr) {
    if (cudaFuncSetAttribute(sw2p_kernel<BM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) !=
        cudaSuccess)
      return 3;
    attr = true;
  }
  sw2p_kernel<BM><<<nblocks, NT, smem, st>>>(
      static_cast<const uint16_t*>(gu), ldh, static_cast<const int*>(sid),
      static_cast<const int*>(eid), static_cast<const int*>(ntp), static_cast<const uint8_t*>(W),
      static_cast<const uint8_t*>(Sc), static_cast<__nv_bfloat16*>(out), ldo, S, clamp, 1.f / clamp);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

}  // namespace

extern "C" {

int sw2p_version() { return 1; }

// grid = nblocks (>= number of align blocks); blocks at or past *ntp / with expert -1 exit.
int sw2p_launch(const void* gu, int ldh, const void* sorted_ids, const void* expert_ids,
                const void* ntp, const void* W, const void* Sc, void* out, int ldo, int S,
                float clamp, int bm, int nblocks, void* stream) {
  if (ldh % 2 != 0 || ldo % 2 != 0 || nblocks <= 0) return nblocks <= 0 ? 0 : 1;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (bm == 16) return launch<16>(gu, ldh, sorted_ids, expert_ids, ntp, W, Sc, out, ldo, S, clamp, nblocks, st);
  if (bm == 32) return launch<32>(gu, ldh, sorted_ids, expert_ids, ntp, W, Sc, out, ldo, S, clamp, nblocks, st);
  return 2;
}

int sw2p_relu2_test(const void* x, void* h, int n, float clamp, void* stream) {
  relu2_test_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(x), static_cast<uint16_t*>(h), n, clamp, 1.f / clamp);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

}  // extern "C"
