// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Sparse MQA prefill (16 heads of 256, BF16 queries, 528-byte FP8 [K | V | 4 scales] rows) for groups of 8 neighbouring
// queries, which select mostly the same rows.
//   plan : one CTA per group ORs a bit per query into a byte per position in SMEM and writes the union of the group's
//          selections: cache row, the row's 4 power-of-two scales as E8M0 bytes, and the byte of members.
//   attn : one CTA per group, one warp per query. The rows of the union pass once through a ring in SMEM; ldmatrix takes
//          one address per lane, so every warp multiplies only the rows its query selected, 32 at a time.
// BF16 q and FP32 p are split into two e4m3 terms (4 + 4 significant bits), each with its own E8M0 block scale, and
// multiply the cached e4m3 K / V as they are. Both products and p stay in registers.
#include "../tpf/tpf_common.cuh"

#include <utility>

namespace smqa {

using namespace tpf;

constexpr int G = 8;                 // queries per group
constexpr int D = 256;               // head size
constexpr int ROW = 528;             // bytes of a cache row
constexpr int CAP = G * 2048;        // rows of a union
constexpr int SEG = 96 * 1024;       // positions per pass of the plan
constexpr int RS = 32;               // rows per stage of the ring
constexpr int NS = 5;                // stages
constexpr int PEND = 64;             // selected rows a warp has not used yet
constexpr float NINF = -__builtin_huge_valf();

struct Plan {
  // [groups][CAP]
  uint32_t* rows;
  uint32_t* scales;
  uint8_t* members;
  int* count;  // [groups]
};

struct Args {
  const uint8_t* kv;
  const int* topk;       // [queries][ldk], positions in the request, -1: none
  const int* req;        // [queries]
  const int* blocks;     // [requests][ldb]
  const uint16_t* q;     // [queries][16][D]
  uint16_t* out;
  long long kv_rows, ldk, ldb, q_tok, q_head, out_tok, out_head;
  int nq, topk_n, page, page_rows;
  float scale_log2;
  Plan plan;
};

// ------------------------------------------------------------------------------------------------------------- plan

__global__ void __launch_bounds__(256, 1) plan_kernel(const Args a, int first) {
  extern __shared__ __align__(16) uint8_t smem[];
  uint32_t* words = reinterpret_cast<uint32_t*>(smem);
  int* totals = reinterpret_cast<int*>(smem + SEG);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q0 = (first + blockIdx.x) * G, nq = min(G, a.nq - q0);
  const long long base = static_cast<long long>(blockIdx.x) * CAP;
  int n = 0;
  for (int qa = 0, qb; qa < nq; qa = qb) {  // one request at a time
    const int req = a.req[q0 + qa];
    for (qb = qa + 1; qb < nq && a.req[q0 + qb] == req;) ++qb;
    const bool mine = warp >= qa && warp < qb;
    const uint4* list = reinterpret_cast<const uint4*>(a.topk + (q0 + warp) * a.ldk);
    int hi = -1;
    if (mine)
      for (int i = lane; i < a.topk_n / 4; i += 32) {
        const uint4 v = list[i];
        hi = max(hi, max(max(static_cast<int>(v.x), static_cast<int>(v.y)), max(static_cast<int>(v.z), static_cast<int>(v.w))));
      }
#pragma unroll
    for (int o = 16; o; o >>= 1) hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    if (lane == 0) totals[warp] = hi;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w) hi = max(hi, totals[w]);
    __syncthreads();
    const int* blocks = a.blocks + req * a.ldb;
    for (int lo = 0; lo <= hi; lo += SEG) {
      const int nw = (min(SEG, hi + 1 - lo) + 3) / 4;
      for (int i = tid; i < nw; i += 256) words[i] = 0;
      __syncthreads();
      if (mine)
        for (int i = lane; i < a.topk_n / 4; i += 32) {
          const uint4 v = list[i];
          const uint32_t p[4] = {v.x - lo, v.y - lo, v.z - lo, v.w - lo};
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (static_cast<int>(p[e] + lo) >= 0 && p[e] < SEG) atomicOr(&words[p[e] >> 2], 1u << (8 * (p[e] & 3) + warp));
        }
      __syncthreads();
      const int per = (nw + 255) / 256 * 32, w0 = warp * per, w1 = min(nw, w0 + per);
      auto count4 = [](uint32_t w) { return __popc((w | ((w | 0x80808080u) - 0x01010101u)) & 0x80808080u); };  // nonzero bytes
      int c = 0;
      for (int i = w0 + lane; i < w1; i += 32) c += count4(words[i]);
#pragma unroll
      for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
      if (lane == 0) totals[warp] = c;
      __syncthreads();
      int at = n;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < warp) at += totals[w];
        n += totals[w];
      }
      __syncthreads();
      for (int i0 = w0; i0 < w1; i0 += 32) {
        const int i = i0 + lane;
        const uint32_t w = i < w1 ? words[i] : 0;
        int sum = count4(w);
        const int own = sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int y = __shfl_up_sync(0xffffffffu, sum, o);
          if (lane >= o) sum += y;
        }
        long long to = base + at + sum - own;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint32_t m = (w >> (8 * e)) & 255u;
          if (!m) continue;
          const int pos = lo + 4 * i + e;
          const int page = pos / a.page;
          const long long row = page < a.ldb ? static_cast<long long>(blocks[page]) * a.page_rows + pos % a.page : -1;
          const bool ok = row >= 0 && row < a.kv_rows;
          a.plan.rows[to] = ok ? static_cast<uint32_t>(row) : 0u;
          a.plan.members[to] = ok ? m : 0u;
          if (ok) {
            const uint4 s = *reinterpret_cast<const uint4*>(a.kv + row * ROW + 2 * D);
            a.plan.scales[to] = s.x >> 23 | s.y >> 23 << 8 | s.z >> 23 << 16 | s.w >> 23 << 24;
          }
          ++to;
        }
        at += __shfl_sync(0xffffffffu, sum, 31);
      }
      __syncthreads();
    }
  }
  if (tid < RS && n % RS + tid < RS && n % RS) a.plan.members[base + n + tid] = 0;
  if (tid == 0) a.plan.count[blockIdx.x] = n;
}

// ------------------------------------------------------------------------------------------------------------- attn

struct __align__(16) Smem {
  uint8_t slot[NS * RS][ROW];
  uint32_t at[G][PEND];      // stage << 8 | slot of a pending row
  uint32_t sc[G][PEND];      // its scales
  uint32_t scales[NS][RS];
  uint8_t members[NS][RS];
  u64 full[NS];
  int oldest[G];             // first stage a warp still needs
  int next;                  // stage to copy
};
static_assert(sizeof(Smem) <= 101376, "smem");

template <int OFF>
__device__ __forceinline__ void ldm(uint32_t (&r)[4], uint32_t p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p), "n"(OFF));
}
template <int OFF>
__device__ __forceinline__ void ldm_t(uint32_t (&r)[4], uint32_t p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p), "n"(OFF));
}
// d += A B^T, 32 e4m3 of k; the scale of row r / column n is byte BA / BB of lane 4 r + 2 TA (+ 1: the second 8 rows) /
// 4 n + TB
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12, %13}, {%11}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB),
        "n"(TB));
}
__device__ __forceinline__ bool mbar_done(u64* b, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(su(b)), "r"(parity) : "memory");
  return r != 0;
}

// The two terms of 4 values: y = hi + lo / 16
__device__ __forceinline__ void split4(uint32_t& hi, uint32_t& lo, float y0, float y1, float y2, float y3) {
  float y[4] = {y0, y1, y2, y3}, h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __uint_as_float((__float_as_uint(y[i]) + 0x00080000u) & 0xFFF00000u);
    y[i] = (y[i] - h[i]) * 16.f;
  }
  hi = e4m3x2(h[0], h[1]) | e4m3x2(h[2], h[3]) << 16;
  lo = e4m3x2(y[0], y[1]) | e4m3x2(y[2], y[3]) << 16;
}
// E8M0 byte that brings a maximum of m into [2^7, 2^8), with room for the byte of the second term, 4 less
__device__ __forceinline__ uint32_t block_exp(float m) { return max(static_cast<int>(__float_as_uint(m) >> 23) - 7, 4); }
__device__ __forceinline__ float inv_exp(uint32_t e) { return __uint_as_float((254u - e) << 23); }
__device__ __forceinline__ float quad_max(float x) {  // over the 4 lanes that hold a row
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}

struct Query {
  uint32_t hi[8][4], lo[8][4];  // A fragments per 32 values of k
  uint32_t shi;                 // scales of 4 blocks of one row
};

__device__ __forceinline__ void load_query(Query& q, const uint16_t* p, long long ldh, int lane) {
  const int r = lane >> 2, t = lane & 3;
  q.shi = 0;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    uint32_t e[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint16_t* row = p + (r + 8 * h) * ldh + 32 * c + 4 * t;
      const uint2 u = *reinterpret_cast<const uint2*>(row), v = *reinterpret_cast<const uint2*>(row + 16);
      float x[8] = {bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y), bf_lo(v.x), bf_hi(v.x), bf_lo(v.y), bf_hi(v.y)};
      float m = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(x[i]));
      e[h] = block_exp(quad_max(m));
      const float inv = inv_exp(e[h]);
      split4(q.hi[c][h], q.lo[c][h], x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
      split4(q.hi[c][2 + h], q.lo[c][2 + h], x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
    }
    if (c >> 2 == t >> 1) q.shi |= e[t & 1] << (8 * (c & 3));
  }
}

template <int C>
__device__ __forceinline__ void qk_step(float (&d)[4][4], const Query& q, uint32_t slo, uint32_t row, uint32_t sk) {
  uint32_t b0[4], b1[4];
  ldm<32 * C>(b0, row);
  ldm<32 * C + 16>(b1, row);
  constexpr int BA = C & 3, TA = C >> 2, BB = C >> 2;
  mma<BA, TA, BB, 0>(d[0], q.hi[C], b0[0], b1[0], q.shi, sk);
  mma<BA, TA, BB, 1>(d[1], q.hi[C], b0[1], b1[1], q.shi, sk);
  mma<BA, TA, BB, 2>(d[2], q.hi[C], b0[2], b1[2], q.shi, sk);
  mma<BA, TA, BB, 3>(d[3], q.hi[C], b0[3], b1[3], q.shi, sk);
  mma<BA, TA, BB, 0>(d[0], q.lo[C], b0[0], b1[0], slo, sk);
  mma<BA, TA, BB, 1>(d[1], q.lo[C], b0[1], b1[1], slo, sk);
  mma<BA, TA, BB, 2>(d[2], q.lo[C], b0[2], b1[2], slo, sk);
  mma<BA, TA, BB, 3>(d[3], q.lo[C], b0[3], b1[3], slo, sk);
}
template <int... C>
__device__ __forceinline__ void qk_all(float (&d)[4][4], const Query& q, uint32_t slo, uint32_t row, uint32_t sk,
                                       std::integer_sequence<int, C...>) {
  (qk_step<C>(d, q, slo, row, sk), ...);
}

// 16 value columns from C on, as two interleaved tiles of 8 (even / odd columns)
template <int C, bool LO>
__device__ __forceinline__ void pv_step(float (&acc)[2][4], const uint32_t (&hi)[4], const uint32_t (&lo)[4], uint32_t sp,
                                        uint32_t row, uint32_t one) {
  uint32_t v[4];
  ldm_t<D + 16 * C>(v, row);
  const uint32_t e0 = prmt(v[0], v[1], 0x6420), o0 = prmt(v[0], v[1], 0x7531);
  const uint32_t e1 = prmt(v[2], v[3], 0x6420), o1 = prmt(v[2], v[3], 0x7531);
  mma<0, 0, 0, 0>(acc[0], hi, e0, e1, sp, one);
  mma<0, 0, 0, 0>(acc[1], hi, o0, o1, sp, one);
  if constexpr (LO) {
    mma<1, 0, 0, 0>(acc[0], lo, e0, e1, sp, one);
    mma<1, 0, 0, 0>(acc[1], lo, o0, o1, sp, one);
  }
}
template <int C0, bool LO, int... C>
__device__ __forceinline__ void pv_half(float (&acc)[16][2][4], const uint32_t (&hi)[4], const uint32_t (&lo)[4],
                                        uint32_t sp, uint32_t row, uint32_t one, std::integer_sequence<int, C...>) {
  (pv_step<C0 + C, LO>(acc[C0 + C], hi, lo, sp, row, one), ...);
}

__global__ void __launch_bounds__(256, 1) attn_kernel(const Args a, int first) {
  extern __shared__ __align__(16) uint8_t smem[];
  Smem& sm = *reinterpret_cast<Smem*>(smem);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = lane & 3;
  const long long query = static_cast<long long>(first + blockIdx.x) * G + warp;
  const long long base = static_cast<long long>(blockIdx.x) * CAP;
  const int nrows = a.plan.count[blockIdx.x], nst = (nrows + RS - 1) / RS;
  const bool live = query < a.nq;
  if (tid < NS) mbar_init(&sm.full[tid], 32);
  if (tid < G) sm.oldest[tid] = 0;
  if (tid == 0) sm.next = 0;
  __syncthreads();

  volatile int* oldest = sm.oldest;
  volatile int* next = &sm.next;
  auto copy_stage = [&]() {
    int v = -1;
    if (lane == 0) {
      const int n = *next;
      if (n < nst) {
        int lo = oldest[0];
#pragma unroll
        for (int w = 1; w < G; ++w) lo = min(lo, oldest[w]);
        if (n < lo + NS && atomicCAS(&sm.next, n, n + 1) == n) v = n;
      }
    }
    v = __shfl_sync(0xffffffffu, v, 0);
    if (v < 0) return false;
    const int s = v % NS, r0 = v * RS;
    const uint32_t row = r0 + lane < nrows ? a.plan.rows[base + r0 + lane] : ~0u;
    cp4(&sm.scales[s][lane], a.plan.scales + base + r0 + lane);
    if (lane < RS / 4) cp4(&sm.members[s][4 * lane], a.plan.members + base + r0 + 4 * lane);
#pragma unroll 4
    for (int i = 0; i < RS; ++i) {
      const uint32_t r = __shfl_sync(0xffffffffu, row, i);
      if (r != ~0u) cp16(&sm.slot[s * RS + i][16 * lane], a.kv + static_cast<long long>(r) * ROW + 16 * lane);
    }
    cp_arrive_noinc(&sm.full[s]);
    return true;
  };

  Query q;
  if (live) load_query(q, a.q + query * a.q_tok, a.q_head, lane);
  const uint32_t slo = q.shi - 0x04040404u;
  float acc[16][2][4], emax[2] = {NINF, NINF}, esum[2] = {0.f, 0.f};
#pragma unroll
  for (int c = 0; c < 16; ++c)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[c][i >> 2][i & 3] = 0.f;

  uint32_t head = 0, tail = 0;
  int in = 0, released = 0;
  while (true) {
    copy_stage();
    while (tail - head < 32 && in < nst && *next > in && mbar_done(&sm.full[in % NS], (in / NS) & 1)) {
      const int s = in % NS;
      const bool sel = live && (sm.members[s][lane] >> warp & 1);
      const uint32_t m = __ballot_sync(0xffffffffu, sel);
      if (sel) {
        const uint32_t i = (tail + __popc(m & ((1u << lane) - 1u))) % PEND;
        sm.at[warp][i] = in << 8 | (s * RS + lane);
        sm.sc[warp][i] = sm.scales[s][lane];
      }
      tail += __popc(m);
      ++in;
      __syncwarp();
    }
    const int n = min(tail - head, 32u);
    int old = n ? static_cast<int>(sm.at[warp][head % PEND] >> 8) : in;
    if (n == 32 || (n && (in == nst || in - old >= NS))) {
      const uint32_t row = su(sm.slot[sm.at[warp][(head + (lane < n ? lane : 0)) % PEND] & 255u]);
      float d[4][4];
#pragma unroll
      for (int i = 0; i < 16; ++i) d[i >> 2][i & 3] = 0.f;
      qk_all(d, q, slo, row, sm.sc[warp][(head + 8 * t + (lane >> 2)) % PEND], std::make_integer_sequence<int, 8>());
      float m0 = NINF, m1 = NINF;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const bool ok = 8 * (i >> 1) + 2 * t + (i & 1) < n;
        float& x = d[i >> 1][i & 1];
        float& y = d[i >> 1][2 + (i & 1)];
        x = ok ? x * a.scale_log2 : NINF;
        y = ok ? y * a.scale_log2 : NINF;
        m0 = fmaxf(m0, x);
        m1 = fmaxf(m1, y);
      }
      m0 = fmaxf(quad_max(m0), emax[0]);
      m1 = fmaxf(quad_max(m1), emax[1]);
      if (__any_sync(0xffffffffu, m0 > emax[0] || m1 > emax[1])) {
        const float f0 = exp2f(emax[0] - m0), f1 = exp2f(emax[1] - m1);
        esum[0] *= f0;
        esum[1] *= f1;
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          float* x = acc[c >> 1][c & 1];
          x[0] *= f0; x[1] *= f0; x[2] *= f1; x[3] *= f1;
        }
        emax[0] = m0;
        emax[1] = m1;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float& x = d[i >> 1][i & 1];
        float& y = d[i >> 1][2 + (i & 1)];
        x = exp2f(x - m0);
        y = exp2f(y - m1);
        esum[0] += x;
        esum[1] += y;
      }
      const uint32_t one = 0x7F7F7F7Fu;
      auto half = [&](auto g) {
        constexpr int g_ = decltype(g)::value;
        float z[16], w0 = 0.f, w1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t s = sm.sc[warp][(head + 8 * (i >> 1) + 2 * t + (i & 1)) % PEND];
          const float sv = __uint_as_float((s >> (16 + 8 * g_) & 255u) << 23);
          const bool ok = 8 * (i >> 1) + 2 * t + (i & 1) < n;
          z[2 * i] = ok ? d[i >> 1][i & 1] * sv : 0.f;
          z[2 * i + 1] = ok ? d[i >> 1][2 + (i & 1)] * sv : 0.f;
          w0 = fmaxf(w0, z[2 * i]);
          w1 = fmaxf(w1, z[2 * i + 1]);
        }
        const uint32_t e0 = block_exp(quad_max(w0)), e1 = block_exp(quad_max(w1));
        const float i0 = inv_exp(e0), i1 = inv_exp(e1);
        uint32_t hi[4], lo[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          split4(hi[2 * j], lo[2 * j], z[8 * j] * i0, z[8 * j + 2] * i0, z[8 * j + 4] * i0, z[8 * j + 6] * i0);
          split4(hi[2 * j + 1], lo[2 * j + 1], z[8 * j + 1] * i1, z[8 * j + 3] * i1, z[8 * j + 5] * i1, z[8 * j + 7] * i1);
        }
        const uint32_t e = t & 1 ? e1 : e0, sp = e | (e - 4) << 8;
        pv_half<8 * g_, true>(acc, hi, lo, sp, row, one, std::make_integer_sequence<int, 8>());
      };
      half(std::integral_constant<int, 0>());
      half(std::integral_constant<int, 1>());
      head += n;
      old = tail != head ? static_cast<int>(sm.at[warp][head % PEND] >> 8) : in;
    } else if (in == nst) {
      break;
    }
    if (old != released) {
      released = old;
      __syncwarp();
      __threadfence_block();
      if (lane == 0) oldest[warp] = old;
    }
  }
  if (lane == 0) oldest[warp] = nst;
  if (!live) return;

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float s = esum[h];
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    esum[h] = s > 0.f ? rcpa(s) : 0.f;
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint16_t* o = a.out + query * a.out_tok + ((lane >> 2) + 8 * h) * a.out_head + 4 * t;
#pragma unroll
    for (int c = 0; c < 16; ++c)
      *reinterpret_cast<uint2*>(o + 16 * c) =
          make_uint2(pack2(acc[c][0][2 * h] * esum[h], acc[c][1][2 * h] * esum[h]),
                     pack2(acc[c][0][2 * h + 1] * esum[h], acc[c][1][2 * h + 1] * esum[h]));
  }
}

}  // namespace smqa

using namespace smqa;

extern "C" {

int smqa_group() { return G; }
long long smqa_scratch_bytes(int groups) { return static_cast<long long>(groups) * (CAP * 9 + 16); }

// All pointers are device pointers; strides in elements, kv rows of 528 bytes. scratch: smqa_scratch_bytes(groups_per_run),
// 16-byte aligned; the queries run in slices of that many groups. phase: 0 both kernels, 1 the plan only.
int smqa_prefill(const void* kv, long long kv_rows, const void* topk, long long ldk, int topk_n, const void* req,
                 const void* blocks, long long ldb, int page, int page_rows, const void* q, long long q_tok, long long q_head,
                 int nq, float scale_log2, void* out, long long out_tok, long long out_head, void* scratch,
                 int groups_per_run, int phase, void* stream) {
  static const bool ready =
      cudaFuncSetAttribute(plan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SEG + 32) == cudaSuccess &&
      cudaFuncSetAttribute(attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Smem)) == cudaSuccess;
  if (!ready || topk_n % 128 || topk_n > CAP / G || groups_per_run < 1) return 1;
  Args a{};
  a.kv = static_cast<const uint8_t*>(kv);
  a.kv_rows = kv_rows;
  a.topk = static_cast<const int*>(topk);
  a.ldk = ldk;
  a.topk_n = topk_n;
  a.req = static_cast<const int*>(req);
  a.blocks = static_cast<const int*>(blocks);
  a.ldb = ldb;
  a.page = page;
  a.page_rows = page_rows;
  a.q = static_cast<const uint16_t*>(q);
  a.q_tok = q_tok;
  a.q_head = q_head;
  a.nq = nq;
  a.scale_log2 = scale_log2;
  a.out = static_cast<uint16_t*>(out);
  a.out_tok = out_tok;
  a.out_head = out_head;
  const long long cells = static_cast<long long>(groups_per_run) * CAP;
  a.plan.rows = static_cast<uint32_t*>(scratch);
  a.plan.scales = a.plan.rows + cells;
  a.plan.members = reinterpret_cast<uint8_t*>(a.plan.scales + cells);
  a.plan.count = reinterpret_cast<int*>(a.plan.members + cells);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const int groups = (nq + G - 1) / G;
  for (int g = 0; g < groups; g += groups_per_run) {
    const int n = min(groups_per_run, groups - g);
    plan_kernel<<<n, 256, SEG + 32, s>>>(a, g);
    if (phase == 0) attn_kernel<<<n, 256, sizeof(Smem), s>>>(a, g);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
}
