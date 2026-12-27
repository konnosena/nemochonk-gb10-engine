// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Sparse MQA prefill (16 heads of 256, BF16 queries, 528-byte FP8 [K | V | 4 scales] rows) for groups of 6 neighbouring
// queries, which select mostly the same rows.
//   plan : one CTA per group ORs a bit per query into a byte per position in SMEM and writes the union of the group's
//          selections (cache row and byte of members) and each query's tiles: the places of 32 of its rows in the union.
//   attn : one CTA per SM and group. Copy warps stream the rows of the union once through slots in SMEM, each reused as
//          soon as its last user is done with it. Two warps per query (8 heads each) multiply the query's tiles: ldmatrix
//          takes one address per lane.
// BF16 q and FP32 p are split into two e4m3 terms (4 + 4 significant bits), each with its own E8M0 block scale, and
// multiply the cached e4m3 K / V as they are. q, both products and p stay in registers.
#include "../tpf/tpf_common.cuh"

#include <type_traits>
#include <utility>

namespace smqa {

using namespace tpf;

constexpr int G = 6;                 // queries per group
constexpr int D = 256;               // head size
constexpr int ROW = 528;             // bytes of a cache row
constexpr int CAP = G * 2048;        // rows of a union
constexpr int SEG = 96 * 1024;       // positions per pass of the plan
constexpr int NW = 2 * G;            // compute warps
constexpr int NC = 4;                // copy warps: one alone issues at most 8 bytes per clock
constexpr int NT = (NW + NC) * 32;
constexpr int BATCH = 16;            // rows copied at once
constexpr int SLOTS = 188;           // rows in SMEM
constexpr int WINDOW = SLOTS / BATCH;  // batches a tile may span, so that the copy never waits for a slot forever
constexpr int NB = 32;               // batches with entries in SMEM
constexpr int TILES = 144;           // most tiles of a query (64 full, CAP / BATCH / WINDOW cut short), its end, 1 read ahead
constexpr uint32_t NONE = 0xffff;
constexpr float NINF = -__builtin_huge_valf();

struct Plan {
  // [groups][CAP]
  uint32_t* rows;
  uint8_t* members;
  uint16_t* tiles;  // [groups][G][TILES][32], NONE: no row; an empty tile ends the list
  int* count;       // [groups]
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
#pragma unroll 8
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
        for (int i = lane; i < a.topk_n / 4; i += 128) {
          uint4 v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) v[j] = list[i + 32 * j];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t p[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const uint32_t o = p[e] - lo;  // -1 and the other passes' positions fall outside
              if (static_cast<int>(p[e]) >= lo && o < SEG) atomicOr(&words[o >> 2], 1u << (8 * (o & 3) + warp));
            }
          }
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
        if (w) {  // 4 positions of one page
          const int pos = lo + 4 * i, page = pos / a.page;
          const long long row = page < a.ldb ? static_cast<long long>(blocks[page]) * a.page_rows + pos % a.page : -1;
          const bool ok = row >= 0 && row + 4 <= a.kv_rows;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const uint32_t m = (w >> (8 * e)) & 255u;
            if (!m) continue;
            a.plan.rows[to] = ok ? static_cast<uint32_t>(row) + e : 0u;
            a.plan.members[to++] = ok ? m : 0u;
          }
        }
        at += __shfl_sync(0xffffffffu, sum, 31);
      }
      __syncthreads();
    }
  }
  if (n % BATCH && n % BATCH + tid < BATCH) a.plan.members[base + n + tid] = 0;
  if (tid == 0) a.plan.count[blockIdx.x] = n;
  __syncthreads();
  if (warp >= G) return;
  uint16_t* places = reinterpret_cast<uint16_t*>(smem) + warp * 2048;
  int c = 0;
#pragma unroll 4
  for (int i = 16 * lane; i < (n + 511) / 512 * 512; i += 512) {
    const uint4 v = i < n ? *reinterpret_cast<const uint4*>(a.plan.members + base + i) : make_uint4(0, 0, 0, 0);
    auto bits = [&](uint32_t w) { return ((w >> warp) & 0x01010101u) * 0x01020408u >> 24; };
    uint32_t m = bits(v.x) | bits(v.y) << 4 | bits(v.z) << 8 | bits(v.w) << 12;
    const int own = __popc(m);
    int sum = own;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, sum, o);
      if (lane >= o) sum += y;
    }
    for (int to = c + sum - own; m; m &= m - 1) places[to++] = i + __ffs(m) - 1;
    c += __shfl_sync(0xffffffffu, sum, 31);
  }
  __syncwarp();
  uint16_t* to = a.plan.tiles + ((static_cast<long long>(blockIdx.x) * G + warp) * TILES) * 32 + lane;
  for (int r = 0, rows = 1; rows; r += rows, to += 32) {
    const uint32_t x = r + lane < c ? places[r + lane] : NONE;
    const uint32_t first = __shfl_sync(0xffffffffu, x, 0) / BATCH;
    const bool in = x != NONE && x / BATCH - first < WINDOW;
    *to = in ? x : NONE;
    rows = __popc(__ballot_sync(0xffffffffu, in));
  }
}

// ------------------------------------------------------------------------------------------------------------- attn

struct __align__(16) Smem {
  uint8_t slot[SLOTS][ROW];
  uint8_t place[NB][BATCH];    // slot of each row
  u64 placed[NB], full[NB];    // the slots are chosen, the rows are in SMEM
  int needed[NW];              // first batch whose places a warp still reads
  uint32_t held[SLOTS];        // compute warps that have not used the row yet: queries of the first, of the second 8 heads
  uint8_t free[BATCH];         // slots for the next batch
};
static_assert(sizeof(Smem) <= 101376, "smem");

template <class T>
__device__ __forceinline__ T now(const T& x) { return *const_cast<const volatile T*>(&x); }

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
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12, %13}, {%11}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB),
        "n"(TB));
}
__device__ __forceinline__ bool arrived(u64* b, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(su(b)), "r"(parity) : "memory");
  return r != 0;
}
#ifdef SMQA_BOUNDED
__device__ int gave_up[4];  // by stage: slots chosen, places free, slots free, rows arrived
#endif
// Waits until all lanes see it. With SMQA_BOUNDED it gives up after 2^31 clocks: false, and the warp has to leave.
template <class F>
__device__ __forceinline__ bool wait_for(int stage, F&& ready) {
#ifdef SMQA_BOUNDED
  const long long start = clock64();
  while (!__all_sync(0xffffffffu, ready()))
    if (__any_sync(0xffffffffu, clock64() - start > 1ll << 31)) {
      if ((threadIdx.x & 31) == 0) atomicAdd(&gave_up[stage], 1);
      return false;
    }
#else
  while (!__all_sync(0xffffffffu, ready())) {}
#endif
  return true;
}
// *p &= mask, after all reads before it
__device__ __forceinline__ void release(uint32_t* p, uint32_t mask) {
  asm volatile("red.release.cta.shared.and.b32 [%0], %1;\n" ::"r"(su(p)), "r"(mask) : "memory");
}

// The two terms of 4 values: y = hi + lo / 16
__device__ __forceinline__ void split4(uint32_t& hi, uint32_t& lo, const float (&y)[4]) {
  float h[4], l[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __uint_as_float((__float_as_uint(y[i]) + 0x00080000u) & 0xFFF00000u);
    if (fabsf(y[i]) < 0.015625f) h[i] = 0.f;  // below the normal range of e4m3
    l[i] = (y[i] - h[i]) * 16.f;
  }
  hi = e4m3x2(h[0], h[1]) | e4m3x2(h[2], h[3]) << 16;
  lo = e4m3x2(l[0], l[1]) | e4m3x2(l[2], l[3]) << 16;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// E8M0 byte that brings a maximum of m into [2^7, 2^8), with room for the byte of the second term, 4 less
__device__ __forceinline__ uint32_t block_exp(float m) { return max(static_cast<int>(__float_as_uint(m) >> 23) - 7, 4); }
__device__ __forceinline__ float inv_exp(uint32_t e) { return __uint_as_float((254u - e) << 23); }
template <int FROM, int TO>
__device__ __forceinline__ float max_over(float x) {  // over the lanes that differ in the bits FROM ... TO
#pragma unroll
  for (int o = FROM; o <= TO; o <<= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}

struct Query {  // 8 heads as B fragments per 32 values of k
  uint32_t hi[8][2], lo[8][2];
  uint32_t scale;  // of block c: byte 2 (c % 2) (+ 1: lo) of lane 4 n + c / 2
};

__device__ __forceinline__ void load_query(Query& q, const uint16_t* p, int lane) {
  const int t = lane & 3;
  q.scale = 0;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const uint2 u = *reinterpret_cast<const uint2*>(p + 32 * c + 4 * t);
    const uint2 v = *reinterpret_cast<const uint2*>(p + 32 * c + 4 * t + 16);
    float x[2][4] = {{bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y)}, {bf_lo(v.x), bf_hi(v.x), bf_lo(v.y), bf_hi(v.y)}};
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(x[i >> 2][i & 3]));
    const uint32_t e = block_exp(max_over<1, 2>(m));
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i >> 2][i & 3] *= inv_exp(e);
    split4(q.hi[c][0], q.lo[c][0], x[0]);
    split4(q.hi[c][1], q.lo[c][1], x[1]);
    if (c >> 1 == t) q.scale |= (e | (e - 4) << 8) << (16 * (c & 1));
  }
}

template <int C>
__device__ __forceinline__ void qk_step(float (&d)[2][4], const Query& q, uint32_t (&a)[2][4], uint32_t r0, uint32_t r1,
                                        uint32_t sk) {
  uint32_t k[2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    k[0][i] = a[0][i];
    k[1][i] = a[1][i];
  }
  if constexpr (C < 7) {
    ldm<32 * C + 32>(a[0], r0);
    ldm<32 * C + 32>(a[1], r1);
  }
  constexpr int BA = C >> 2, BB = 2 * (C & 1), TB = C >> 1;
  mma<BA, 0, BB, TB>(d[0], k[0], q.hi[C], sk, q.scale);
  mma<BA, 1, BB, TB>(d[1], k[1], q.hi[C], sk, q.scale);
  mma<BA, 0, BB + 1, TB>(d[0], k[0], q.lo[C], sk, q.scale);
  mma<BA, 1, BB + 1, TB>(d[1], k[1], q.lo[C], sk, q.scale);
}
template <int... C>
__device__ __forceinline__ void qk_all(float (&d)[2][4], const Query& q, uint32_t r0, uint32_t r1, uint32_t sk,
                                       std::integer_sequence<int, C...>) {
  uint32_t a[2][4];
  ldm<0>(a[0], r0);
  ldm<0>(a[1], r1);
  (qk_step<C>(d, q, a, r0, r1, sk), ...);
}

struct Prob {  // p x the value scales of columns 0-127 / 128-255 as B fragments: [half][hi, lo]
  uint32_t b[2][2][2];
  uint32_t scale;  // byte 2 half + (hi, lo)
};

// 16 value columns from 16 C on: even columns are rows 0-7 of the tile, odd ones 8-15
template <int C>
__device__ __forceinline__ void pv_step(float (&acc)[4], const Prob& p, uint32_t (&v)[4], uint32_t row, uint32_t one) {
  const uint32_t a[4] = {prmt(v[0], v[1], 0x6420), prmt(v[0], v[1], 0x7531), prmt(v[2], v[3], 0x6420),
                         prmt(v[2], v[3], 0x7531)};
  if constexpr (C < 15) ldm_t<D + 16 * C + 16>(v, row);
  mma<0, 0, 2 * (C >> 3), 0>(acc, a, p.b[C >> 3][0], one, p.scale);
  mma<0, 0, 2 * (C >> 3) + 1, 0>(acc, a, p.b[C >> 3][1], one, p.scale);
}
template <int... C>
__device__ __forceinline__ void pv_all(float (&acc)[16][4], const Prob& p, uint32_t row, std::integer_sequence<int, C...>) {
  uint32_t v[4];
  ldm_t<D>(v, row);
  (pv_step<C>(acc[C], p, v, row, 0x7F7F7F7Fu), ...);
}

// Copies rows 4 PART ... 4 PART + 3 of every batch; part 0 chooses the slots.
template <int PART>
__device__ __forceinline__ void copy_rows(Smem& sm, const Args& a, long long base, int batches, int lane) {
  // Lanes 0-15 hold even batches, 16-31 odd ones, read 4 pairs ahead.
  const int i = lane & (BATCH - 1);
  uint32_t row[4], member[4];
  auto read = [&](int pair, int k) {
    const long long at = base + min(pair * 2 * BATCH, CAP - 2 * BATCH) + lane;
    row[k] = a.plan.rows[at];
    member[k] = a.plan.members[at];
  };
#pragma unroll
  for (int k = 0; k < 4; ++k) read(k, k);
  for (int b = 0; b < batches; ++b) {
    const int e = b % NB, odd = b & 1;
    const bool mine = lane >> 4 == odd && member[0];
    const uint32_t some = __ballot_sync(0xffffffffu, mine) >> (BATCH * odd);
    uint32_t at;
    if constexpr (PART == 0) {
      if (!wait_for(1, [&] { return lane >= NW || now(sm.needed[lane]) > b - NB; })) return;
      const int want = __popc(some);
      const bool ok = wait_for(2, [&] {
        uint32_t used[SLOTS / 32 + 1];
#pragma unroll
        for (int k = 0; k <= SLOTS / 32; ++k)
          used[k] = lane + 32 * k < SLOTS ? now(sm.held[lane + 32 * k]) : 1;
        int found = 0;
#pragma unroll
        for (int k = 0; k <= SLOTS / 32; ++k) {
          const uint32_t m = __ballot_sync(0xffffffffu, used[k] == 0);
          const int to = found + __popc(m & ((1u << lane) - 1u));
          if (used[k] == 0 && to < BATCH) sm.free[to] = lane + 32 * k;
          found += __popc(m);
        }
        return found >= want;
      });
      if (!ok) return;
      __syncwarp();
      at = now(sm.free[__popc(some & ((1u << i) - 1u))]);
      if (mine) {
        sm.held[at] = member[0] | member[0] << G;
        sm.place[e][i] = at;
        cp16(&sm.slot[at][2 * D], a.kv + static_cast<long long>(row[0]) * ROW + 2 * D);
      }
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(&sm.placed[e]);
        mbar_arrive(&sm.full[e]);
      }
    } else {
      if (!wait_for(0, [&] { return arrived(&sm.placed[e], (b / NB) & 1); })) return;
      at = now(sm.place[e][i]);
    }
    auto copy = [&](int j) {
      const uint32_t x = __shfl_sync(0xffffffffu, row[0], j + BATCH * odd), y = __shfl_sync(0xffffffffu, at, j + BATCH * odd);
      cp16(&sm.slot[y][16 * lane], a.kv + static_cast<long long>(x) * ROW + 16 * lane);
    };
    constexpr int N = BATCH / NC;
    if (some == (1u << BATCH) - 1u) {
#pragma unroll
      for (int j = 0; j < N; ++j) copy(PART * N + j);
    } else {
      for (uint32_t left = some & ((1u << N) - 1u) << (PART * N); left; left &= left - 1) copy(__ffs(left) - 1);
    }
    cp_arrive_noinc(&sm.full[e]);
    if (odd) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        row[k] = row[k + 1];
        member[k] = member[k + 1];
      }
      read(b / 2 + 4, 3);
    }
  }
}

__global__ void __launch_bounds__(NT, 1) attn_kernel(const Args a, int first) {
  extern __shared__ __align__(16) uint8_t smem[];
  Smem& sm = *reinterpret_cast<Smem*>(smem);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = lane & 3, g = lane >> 2;
  const long long base = static_cast<long long>(blockIdx.x) * CAP;
  const int batches = (a.plan.count[blockIdx.x] + BATCH - 1) / BATCH;
  if (tid < NB) {
    mbar_init(&sm.placed[tid], 1);
    mbar_init(&sm.full[tid], 32 * NC + 1);
  }
  if (tid < SLOTS) sm.held[tid] = 0;
  if (tid < NW) sm.needed[tid] = 0;
  __syncthreads();
  if (warp >= NW) {
    if (warp == NW) copy_rows<0>(sm, a, base, batches, lane);
    if (warp == NW + 1) copy_rows<1>(sm, a, base, batches, lane);
    if (warp == NW + 2) copy_rows<2>(sm, a, base, batches, lane);
    if (warp == NW + 3) copy_rows<3>(sm, a, base, batches, lane);
    return;
  }

  const int member = warp >> 1, half = 8 * (warp & 1);
  const long long query = static_cast<long long>(first + blockIdx.x) * G + member;
  const bool live = query < a.nq;
  Query q;
  if (live) load_query(q, a.q + query * a.q_tok + (half + g) * a.q_head, lane);
  float acc[16][4], emax[2] = {NINF, NINF}, esum[2] = {0.f, 0.f};  // columns of acc, emax, esum: heads 2 t, 2 t + 1
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;

  const uint16_t* list = a.plan.tiles + ((static_cast<long long>(blockIdx.x) * G + member) * TILES) * 32 + lane;
  uint32_t row = list[0], next = list[32];  // place in the union of this lane's row of the tile, of the next tile
  int begin = __shfl_sync(0xffffffffu, row, 0) / BATCH;  // first batch of the tile
  int full = 0;                                          // batches known to be in SMEM
  // The entries of a batch may be replaced once no warp needs them: neither its places nor to see its arrival. Has to be
  // said while waiting too: the next tile can begin more than NB batches after the last one.
  auto publish = [&] {
    if (lane == 0) sm.needed[warp] = min(begin, full);
  };
  while (true) {
    const int n = __popc(__ballot_sync(0xffffffffu, row != NONE));
    if (n == 0) break;
    const int last = __shfl_sync(0xffffffffu, row, n - 1) / BATCH;
    while (full <= last) {
      if (!wait_for(3, [&] { return arrived(&sm.full[full % NB], (full / NB) & 1); })) return;
      ++full;
      publish();
    }
    const uint32_t slot = lane < n ? now(sm.place[row / BATCH % NB][row % BATCH]) : 0, addr = su(sm.slot[slot]);
    begin = __shfl_sync(0xffffffffu, next, 0) / BATCH;
    publish();
    uint32_t scale = 0;  // E8M0 bytes: K halves, V halves
    if (lane < n) {
      const uint4 v = *reinterpret_cast<const uint4*>(&sm.slot[slot][2 * D]);
      scale = v.x >> 23 | v.y >> 23 << 8 | v.z >> 23 << 16 | v.w >> 23 << 24;
    }
    float d[2][4] = {};
    qk_all(d, q, __shfl_sync(0xffffffffu, addr, lane & 15) + 16 * (lane >> 4),
           __shfl_sync(0xffffffffu, addr, 16 + (lane & 15)) + 16 * (lane >> 4), __shfl_sync(0xffffffffu, scale, 8 * t + g),
           std::make_integer_sequence<int, 8>());

    float m[2] = {NINF, NINF};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float& x = d[i >> 2][i & 3];
      x = g + 8 * (i >> 1) < n ? x * a.scale_log2 : NINF;
      m[i & 1] = fmaxf(m[i & 1], x);
    }
    uint32_t sv[4], top = 0;  // exponents of the value scales, first half in the low bits
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t s = __shfl_sync(0xffffffffu, scale, g + 8 * k);
      sv[k] = (s >> 16 & 0xff) | (s >> 24) << 16;
      top = __vmaxu2(top, sv[k]);
    }
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) top = __vmaxu2(top, __shfl_xor_sync(0xffffffffu, top, o));
    m[0] = fmaxf(max_over<4, 16>(m[0]), emax[0]);
    m[1] = fmaxf(max_over<4, 16>(m[1]), emax[1]);
    if (__any_sync(0xffffffffu, m[0] > emax[0] || m[1] > emax[1])) {
      const float f[2] = {ex2(emax[0] - m[0]), ex2(emax[1] - m[1])};
#pragma unroll
      for (int c = 0; c < 64; ++c) acc[c >> 2][c & 3] *= f[c & 1];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        esum[h] *= f[h];
        emax[h] = m[h];
      }
    }
    Prob p;
    {
      float y[2][2][4];  // [head][half][row]
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        // p s as y in [0, 2^7], times 2^-7 max(s)
        const uint32_t f = __vsubus2(sv[k] + 0x00860086u, top);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float x = ex2(d[k >> 1][2 * (k & 1) + h] - emax[h]);
          esum[h] += x;
          y[h][0][k] = x * __uint_as_float(f << 23);
          y[h][1][k] = x * __uint_as_float(f >> 16 << 23);
        }
      }
      uint32_t w[2][2][2];  // [head][half][hi, lo], bytes: the lane's 4 rows
#pragma unroll
      for (int i = 0; i < 4; ++i) split4(w[i >> 1][i & 1][0], w[i >> 1][i & 1][1], y[i >> 1][i & 1]);
      // lane (head n, t) takes the rows of lanes g = 2 t, 2 t + 1 that hold head n
      const int from = 8 * t + (g >> 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t w0 = w[0][i >> 1][i & 1], w1 = w[1][i >> 1][i & 1];
        const uint32_t x = __shfl_sync(0xffffffffu, g & 1 ? w1 : w0, from + 4 * (g & 1));
        const uint32_t y1 = __shfl_sync(0xffffffffu, g & 1 ? w0 : w1, from + 4 * (~g & 1));
        const uint32_t u0 = g & 1 ? y1 : x, u1 = g & 1 ? x : y1;
        p.b[i >> 1][i & 1][0] = prmt(u0, u1, 0x5140);
        p.b[i >> 1][i & 1][1] = prmt(u0, u1, 0x7362);
      }
      p.scale = (top & 0xffff) * 0x0101u + (top >> 16) * 0x01010000u - 0x0b070b07u;
    }
    pv_all(acc, p, addr, std::make_integer_sequence<int, 16>());
    if (lane < n) release(&sm.held[slot], ~(1u << (warp & 1 ? G + member : member)));
    row = next;
    list += 32;
    next = list[32];
  }
  if (lane == 0) sm.needed[warp] = 1 << 30;
  if (!live) return;

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float x = esum[h];
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    x = x > 0.f ? rcpa(x) : 0.f;
    uint16_t* o = a.out + query * a.out_tok + (half + 2 * t + h) * a.out_head + 2 * g;
#pragma unroll
    for (int c = 0; c < 16; ++c) *reinterpret_cast<uint32_t*>(o + 16 * c) = pack2(acc[c][h] * x, acc[c][2 + h] * x);
  }
}

}  // namespace smqa

using namespace smqa;

extern "C" {

int smqa_group() { return G; }
#ifdef SMQA_BOUNDED
// Waits given up since the last call, by stage
int smqa_gave_up(int* stages) {
  const int zero[4] = {};
  return cudaMemcpyFromSymbol(stages, gave_up, sizeof(gave_up)) != cudaSuccess ||
         cudaMemcpyToSymbol(gave_up, zero, sizeof(zero)) != cudaSuccess;
}
#endif
long long smqa_scratch_bytes(int groups) { return static_cast<long long>(groups) * (CAP * 5 + G * TILES * 64 + 16); }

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
  a.plan.members = reinterpret_cast<uint8_t*>(a.plan.rows + cells);
  a.plan.tiles = reinterpret_cast<uint16_t*>(a.plan.members + cells);
  a.plan.count = reinterpret_cast<int*>(a.plan.tiles + static_cast<long long>(groups_per_run) * G * TILES * 32);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const int groups = (nq + G - 1) / G;
  const int runs = (groups + groups_per_run - 1) / groups_per_run, step = (groups + runs - 1) / runs;
  for (int g = 0; g < groups; g += step) {
    const int n = min(step, groups - g);
    plan_kernel<<<n, 256, SEG + 32, s>>>(a, g);
    if (phase == 0) attn_kernel<<<n, NT, sizeof(Smem), s>>>(a, g);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
}
