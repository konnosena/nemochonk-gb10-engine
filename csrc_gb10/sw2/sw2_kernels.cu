// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Sparse routed-expert down-projection (W2) for NemoChonk / ML5 latent MoE.
//
// h = relu(clamp(x W1))^2 is exactly zero for most intermediate neurons k. Since 0 * w == 0,
// the rows k of W2 whose h[k] is zero in every slot routed to an expert contribute nothing and
// are skipped. W2 is stored k-major so that each k row is contiguous:
//   W  : uint8 [E, K, N/2]   byte j of row k: low nibble = column j, high nibble = column j + N/2
//   Sc : uint8 [E, K/32, N]  E8M0 block scale of (k-group, column), or packed (scales within 112..127):
//        uint8 [E, K/32, N/2]  the low 4 bits of each scale byte, nibbles as in W
// Values and scales are the checkpoint's MXFP4 bytes, only re-ordered (exact).
//
// sw2_sparse: one CTA per (moe_align block of <= BM slots of one expert, K split).
//   It stages the h tile of its slots in smem, builds the ordered list of k with any nonzero h
//   (union over the block's slots) and streams only those W rows. TEAMS row-teams of 96 threads
//   (4 bytes = 8 columns per thread) take contiguous chunks of the active list; the teams are
//   reduced in smem and the CTA writes fp32 partial sums P[ksplit, slot, N].
// sw2_reduce: out[t, :] = sum_j w[t, j] * sum_ks P[ks, t*topk + j, :] over valid slots
//   (topk_id >= 0); rows without a valid slot are left untouched (moe_fused_mul_sum contract).
//
// Everything per step is read from device memory (graph capturable, fixed grid, no host sync).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int N = 768;            // expert output (latent) dim
constexpr int HALF = N / 2;       // bytes per W row
constexpr int TPR = HALF / 4;     // 96 threads per row-team, 4 bytes (8 columns) each
constexpr int BM = 8;             // max slots per align block
constexpr int KC = 1024;          // k staged per smem tile

struct __align__(16) Smem {
  union {
    uint16_t h[KC][BM];           // 16 KB raw bf16 bits of the h tile
    float red[BM][N];             // 24 KB team reduction
  } u;
  uint16_t act[KC];
  int wcnt[16];
  int slot[BM];
  int nv;
};

// column of accumulator c (0..7) for thread lt: pairs (lo,hi) of bf16x2 decode, see decode8
__device__ __forceinline__ int col_of(int lt, int c) {
  // c = 2*p + q, p = pair index 0..3, q = element 0/1 of the pair
  const int p = c >> 1, q = c & 1;
  const int byte = (p >> 1) + 2 * q;      // p0:(b0,b2) p1:(b0,b2) p2:(b1,b3) p3:(b1,b3)
  const int hi = p & 1;                   // p1, p3 = high nibbles
  return hi * HALF + lt * 4 + byte;
}

// 8 values e2m1 * 2^-126 (exact, incl. denormal) as fp32, order as col_of
__device__ __forceinline__ void decode8(uint32_t w, float (&f)[8]) {
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint32_t u = w >> (4 * p);
    uint32_t b = ((u & 0x00070007u) << 6) | ((u & 0x00080008u) << 12);  // bf16x2 bits
    f[2 * p] = __uint_as_float(b << 16);
    f[2 * p + 1] = __uint_as_float(b & 0xFFFF0000u);
  }
}

// scale multipliers 2^(sb-1) for the 8 columns of decode8 (sb <= 128 checked at load)
template <bool PACKED>
__device__ __forceinline__ void scales8(uint32_t slo, uint32_t shi, float (&s)[8]) {
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int p = c >> 1, q = c & 1;
    const int bit = 8 * ((p >> 1) + 2 * q);
    const uint32_t sb = PACKED ? 0x70u | ((slo >> (bit + 4 * (p & 1))) & 0xFu)
                               : (((p & 1) ? shi : slo) >> bit) & 0xFFu;
    s[c] = __uint_as_float((sb + 126u) << 23);
  }
}

template <int NVB, bool PACKED>
__device__ __forceinline__ void run_rows(const Smem& sm, int a_beg, int a_end, int lt,
                                         const uint8_t* __restrict__ We,
                                         const uint8_t* __restrict__ Se, int kc,
                                         float (&acc)[BM][8]) {
  // rows in flight per thread: more would spill registers
  constexpr int U = PACKED ? 8 : 6;
  int cur_g = -1;
  float sm8[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) sm8[c] = 0.f;
  for (int a0 = a_beg; a0 < a_end; a0 += U) {
    uint32_t wv[U], slo[U], shi[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int a = a0 + u;
      if (a < a_end) {
        const int k = kc + sm.act[a];
        wv[u] = __ldg(reinterpret_cast<const unsigned int*>(We + (size_t)k * HALF) + lt);
        const unsigned int* sp = reinterpret_cast<const unsigned int*>(
            Se + (size_t)(k >> 5) * (PACKED ? HALF : N));
        slo[u] = __ldg(sp + lt);
        if (!PACKED) shi[u] = __ldg(sp + TPR + lt);
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int a = a0 + u;
      if (a < a_end) {
        const int kl = sm.act[a], g = (kc + kl) >> 5;
        if (g != cur_g) {
          cur_g = g;
          scales8<PACKED>(slo[u], shi[u], sm8);
        }
        const uint4 hr = *reinterpret_cast<const uint4*>(&sm.u.h[kl][0]);
        const uint32_t hw[4] = {hr.x, hr.y, hr.z, hr.w};
        float f[8];
        decode8(wv[u], f);
#pragma unroll
        for (int c = 0; c < 8; ++c) f[c] *= sm8[c];
#pragma unroll
        for (int i = 0; i < NVB; ++i) {
          const float hv =
              __uint_as_float((i & 1) ? hw[i >> 1] & 0xFFFF0000u : hw[i >> 1] << 16);
#pragma unroll
          for (int c = 0; c < 8; ++c) acc[i][c] = fmaf(hv, f[c], acc[i][c]);
        }
      }
    }
  }
}

template <int TEAMS, bool PACKED>
__global__ void __launch_bounds__(TPR * TEAMS, 4 / TEAMS)
sw2_sparse_kernel(const __nv_bfloat16* __restrict__ h, int ldh,
                  const int32_t* __restrict__ sorted_ids,
                  const int32_t* __restrict__ expert_ids,
                  const int32_t* __restrict__ ntp, int align_bs,
                  const uint8_t* __restrict__ W, const uint8_t* __restrict__ Sc,
                  float* __restrict__ P, int S, int K, int kper,
                  unsigned long long* __restrict__ stats) {
  constexpr int NT = TPR * TEAMS;
  __shared__ Smem sm;
  const int b = blockIdx.x, ks = blockIdx.y, tid = threadIdx.x;
  const int num_slots = __ldg(ntp), e = __ldg(expert_ids + b);
  if (b * align_bs >= num_slots || e < 0) return;
  if (tid == 0) {
    int nv = 0;
    for (int i = 0; i < align_bs && i < BM; ++i) {
      const int s = __ldg(sorted_ids + b * align_bs + i);
      if (s < S) sm.slot[nv++] = s;
    }
    sm.nv = nv;
  }
  __syncthreads();
  const int nv = sm.nv;
  if (nv == 0) return;

  const int team = tid / TPR, lt = tid % TPR;
  const int warp = tid >> 5, lane = tid & 31;
  float acc[BM][8];
#pragma unroll
  for (int i = 0; i < BM; ++i)
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[i][c] = 0.f;

  const uint8_t* We = W + (size_t)e * K * HALF;
  const uint8_t* Se = Sc + (size_t)e * (K / 32) * (PACKED ? HALF : N);
  const int kbeg = ks * kper, kend = min(K, kbeg + kper);
  unsigned long long nact_total = 0;

  for (int kc = kbeg; kc < kend; kc += KC) {
    const int kcn = min(KC, kend - kc);
    const int vpr = kcn / 8;  // 16-byte vectors per slot row
    for (int v = tid; v < BM * vpr; v += NT) {
      const int i = v / vpr, j = v - i * vpr;
      uint4 x = make_uint4(0, 0, 0, 0);
      if (i < nv) {
        x = __ldg(reinterpret_cast<const uint4*>(h + (size_t)sm.slot[i] * ldh + kc) + j);
      }
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int c = 0; c < 8; ++c) sm.u.h[8 * j + c][i] = (uint16_t)(xw[c >> 1] >> (16 * (c & 1)));
    }
    __syncthreads();
    int nact = 0;
    for (int k0 = 0; k0 < kcn; k0 += NT) {
      const int kl = k0 + tid;
      bool f = false;
      if (kl < kcn) {
        const uint4 x = *reinterpret_cast<const uint4*>(&sm.u.h[kl][0]);
        f = ((x.x | x.y | x.z | x.w) & 0x7FFF7FFFu) != 0;
      }
      const unsigned bal = __ballot_sync(0xffffffffu, f);
      if (lane == 0) sm.wcnt[warp] = __popc(bal);
      __syncthreads();
      int off = nact, tot = 0;
#pragma unroll
      for (int w = 0; w < NT / 32; ++w) {
        const int c = sm.wcnt[w];
        if (w < warp) off += c;
        tot += c;
      }
      if (f) sm.act[off + __popc(bal & ((1u << lane) - 1u))] = (uint16_t)kl;
      nact += tot;
      __syncthreads();
    }
    const int chunk = (nact + TEAMS - 1) / TEAMS;
    const int a_beg = min(nact, team * chunk), a_end = min(nact, a_beg + chunk);
    if (nv == 1) run_rows<1, PACKED>(sm, a_beg, a_end, lt, We, Se, kc, acc);
    else if (nv == 2) run_rows<2, PACKED>(sm, a_beg, a_end, lt, We, Se, kc, acc);
    else if (nv <= 4) run_rows<4, PACKED>(sm, a_beg, a_end, lt, We, Se, kc, acc);
    else run_rows<8, PACKED>(sm, a_beg, a_end, lt, We, Se, kc, acc);
    nact_total += nact;
    __syncthreads();
  }
  // deterministic team reduction (fixed order: team 0 stores, teams 1.. add in turn)
#pragma unroll
  for (int t = 0; t < TEAMS; ++t) {
    if (team == t) {
#pragma unroll
      for (int i = 0; i < BM; ++i) {
        if (i < nv) {
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            float* r = &sm.u.red[i][col_of(lt, c)];
            *r = (t == 0) ? acc[i][c] : *r + acc[i][c];
          }
        }
      }
    }
    __syncthreads();
  }
  for (int x = tid; x < nv * (N / 4); x += NT) {
    const int i = x / (N / 4), n4 = x - i * (N / 4);
    const float4 v = reinterpret_cast<const float4*>(&sm.u.red[i][0])[n4];
    reinterpret_cast<float4*>(P + ((size_t)ks * S + sm.slot[i]) * N)[n4] = v;
  }
  if (stats != nullptr && tid == 0) {
    atomicAdd(stats + 0, (unsigned long long)nact_total);     // W rows read
    atomicAdd(stats + 1, (unsigned long long)(kend - kbeg));  // W rows dense
    atomicAdd(stats + 2, (unsigned long long)nv);             // slots
  }
}

// out[t, n] (bf16) = sum_j valid(t,j) w[t,j] * sum_ks P[ks, t*topk+j, n]; 192 threads x float4.
__global__ void __launch_bounds__(192)
sw2_reduce_kernel(const float* __restrict__ P, int S, int ksplit,
                  const float* __restrict__ topk_w, const int32_t* __restrict__ topk_ids,
                  int topk, __nv_bfloat16* __restrict__ out, int ldo) {
  const int t = blockIdx.x, n4 = threadIdx.x;
  bool any = false;
  for (int j = 0; j < topk; ++j) any |= __ldg(topk_ids + t * topk + j) >= 0;
  if (!any) return;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int j = 0; j < topk; ++j) {
    if (__ldg(topk_ids + t * topk + j) < 0) continue;
    const float w = __ldg(topk_w + t * topk + j);
    const int s = t * topk + j;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int ks = 0; ks < ksplit; ++ks) {
      const float4 v = reinterpret_cast<const float4*>(P + ((size_t)ks * S + s) * N)[n4];
      sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    acc.x = fmaf(w, sum.x, acc.x); acc.y = fmaf(w, sum.y, acc.y);
    acc.z = fmaf(w, sum.z, acc.z); acc.w = fmaf(w, sum.w, acc.w);
  }
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * ldo + n4 * 4);
  o[0] = __floats2bfloat162_rn(acc.x, acc.y);
  o[1] = __floats2bfloat162_rn(acc.z, acc.w);
}

}  // namespace

extern "C" {

int sw2_n() { return N; }
int sw2_bm() { return BM; }
int sw2_layout() { return 3; }  // 3 = split nibble packing (low = col j, high = col j + N/2), packed scales

// grid = (nblocks, ksplit); nblocks must cover every block below *ntp (<= num slots).
int sw2_sparse_launch(const void* h, int ldh, const void* sorted_ids, const void* expert_ids,
                      const void* ntp, int align_bs, const void* W, const void* Sc, int packed,
                      void* P, int S, int K, int ksplit, int nblocks, int teams, void* stats,
                      void* stream) {
  if (align_bs > BM || K % (32 * ksplit) != 0 || (K / ksplit) % 8 != 0 || ldh % 8 != 0) return 1;
  if (nblocks <= 0) return 0;
  dim3 grid(nblocks, ksplit);
  auto args = [&](auto kern, int nt) {
    kern<<<grid, nt, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)h, ldh, (const int32_t*)sorted_ids, (const int32_t*)expert_ids,
        (const int32_t*)ntp, align_bs, (const uint8_t*)W, (const uint8_t*)Sc, (float*)P, S, K,
        K / ksplit, (unsigned long long*)stats);
  };
  if (teams == 2) packed ? args(sw2_sparse_kernel<2, true>, TPR * 2) : args(sw2_sparse_kernel<2, false>, TPR * 2);
  else if (teams == 4) packed ? args(sw2_sparse_kernel<4, true>, TPR * 4) : args(sw2_sparse_kernel<4, false>, TPR * 4);
  else return 2;
  return (int)cudaGetLastError();
}

int sw2_reduce_launch(const void* P, int S, int ksplit, const void* topk_w, const void* topk_ids,
                      int M, int topk, void* out, int ldo, void* stream) {
  if (M <= 0) return 0;
  sw2_reduce_kernel<<<M, N / 4, 0, (cudaStream_t)stream>>>(
      (const float*)P, S, ksplit, (const float*)topk_w, (const int32_t*)topk_ids, topk,
      (__nv_bfloat16*)out, ldo);
  return (int)cudaGetLastError();
}

}  // extern "C"
