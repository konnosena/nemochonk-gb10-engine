// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Persistent GEMM loop of the fused prefill-trunk kernels: out-tile = 128 rows x 128 columns, operands NVFP4 (e2m1,
// e4m3 scale / 16) or MXFP8 (e4m3, E8M0 / 32), FP32 accumulators in 8 warps of 64 x 32, then an epilogue functor that
// works on the whole tile in SMEM (BF16) and writes what the next pass wants to read. It runs on 2 warps of its own during
// the next tile's k loop, so the MMAs only pause to put the tile down.
//   * Stages are copied by 2 producer warps with cp.async into a ring of 3; completion and reuse of a stage are signalled
//     by mbarriers, and the ring runs on into the next tile.
//   * A stage in SMEM: 64 bytes of k per row of A, the same of B, then the scales of each. Every copy instruction fills
//     one contiguous block: gaps between the rows cost the GB10 a third more time. Rows 64 bytes apart would give ldmatrix
//     bank conflicts, so the four 16-byte chunks of a row are swapped by its number (chunk()).
//   * B (weights) lies in memory as in SMEM: [N / 128][stage]{[128 rows][64 bytes of k, swapped], [128 rows][scales]}.
//     A's scales are copied for GS stages at once: fewer would fetch the same 32-byte sectors again.
//   * one CTA per SM walks the tiles tile = blockIdx, blockIdx + grid, ... (TileOrder): A in chunks of rows that stay in
//     L2 for all columns of B, and in a chunk M fastest, so that a B tile stays in L2 for its M neighbours.
//   * SMEM: 95 KB of the 99 KB a block may use.
#pragma once
#include "tpf_common.cuh"

namespace tpf {

constexpr int BM = 128, BN = 128;
constexpr int NW = (BM / 64) * (BN / 32);
constexpr int NWP = 2, NWE = 2;  // producer and epilogue warps
constexpr int NTC = NW * 32, NTP = NWP * 32, NTE = NWE * 32, NT = NTC + NTP + NTE;
constexpr int SB = 64;                      // bytes of k per stage and row
template <bool FP4>
constexpr int GS = FP4 ? 2 : 4;            // stages per copy of A's scales (16 / 8 bytes per row)
template <bool FP4>
constexpr int SCB = FP4 ? 8 : 2;           // bytes of scales per stage and row
constexpr int NST = 3;
constexpr int E_LD = BN + 8;                // BF16 row stride of the output tile

struct Operands {
  // up to two segments along k: the first kb0 bytes per row, then the other KB - kb0
  const uint8_t* a[2];   // A [rows][k bytes]
  const uint8_t* as[2];  // A scales [rows][k bytes / 8 (FP4), / 32 (FP8)]
  const uint8_t* b[2];   // B, see above
  int kb0, KB;           // multiples of SB x GS
  const float* ts;       // FP4: A row factors [rows]
  float gs;              // FP4: 1 / weight global scale
};

struct TileOrder {
  int NM, NN, MC;  // tiles along M / N, M tiles per chunk
  __device__ __forceinline__ int2 operator()(int tile) const {  // -> m, n
    const int c = tile / (MC * NN), mc = min(MC, NM - c * MC), i = tile - c * MC * NN;
    return make_int2(c * MC + i % mc, i / mc);
  }
};

constexpr int OB = BM * SB, OAS = OB + BN * SB, OBS = OAS + BM * 16, STAGE = OBS + BN * 8;  // B, scales of A and B

// Where the c-th 16 bytes of row r lie among the rows of a stage: 8 neighbouring rows have theirs in 8 different columns
// of the 128 bytes that SMEM reads at once.
__device__ __forceinline__ int chunk(int r, int c) { return r * SB + 16 * (c ^ ((r >> 1) & 3)); }

struct __align__(128) SmemGemm {
  uint8_t st[NST * STAGE];
  __nv_bfloat16 e[BM][E_LD];  // the output tile
  float ts[BM];               // its row factors (FP4)
  u64 full[NST], empty[NST], e_full, e_free;
  __device__ __forceinline__ uint8_t* stage(int i) { return st + i * STAGE; }
};

// A stage's place in its segment.
struct Stage {
  bool second;
  int k, num;  // index, number of stages
};
__device__ __forceinline__ Stage locate(const Operands& p, int c) {
  const int n0 = p.kb0 / SB;
  return c < n0 ? Stage{false, c, n0} : Stage{true, c - n0, p.KB / SB - n0};
}

// This thread's share of stage c of the tile at (row0, n0). Four neighbouring lanes copy one row's 64 bytes, so an
// instruction asks for whole sectors.
template <bool FP4>
__device__ __forceinline__ void load_stage(const Operands& p, SmemGemm& sm, int i_st, int row0, int nrows, int n0, int c) {
  const int tid = threadIdx.x - NTC;
  uint8_t* st = sm.stage(i_st);
  const Stage s = locate(p, c);
  const uint8_t* a = s.second ? p.a[1] : p.a[0];
#pragma unroll
  for (int i = 0; i < BM / (NTP / 4); ++i) {
    const int r = i * (NTP / 4) + (tid >> 2), R = row0 + r, c = (tid & 3) ^ ((r >> 1) & 3);
    if (R >= 0 && R < nrows) cp16(st + r * SB + 16 * (tid & 3), a + (static_cast<long long>(R) * s.num + s.k) * SB + 16 * c);
  }
  if (s.k % GS<FP4> == 0) {
    const uint8_t* as = s.second ? p.as[1] : p.as[0];
#pragma unroll
    for (int i = 0; i < BM / NTP; ++i) {
      const int r = i * NTP + tid, R = row0 + r;
      if (R < 0 || R >= nrows) continue;
      const uint8_t* src = as + (static_cast<long long>(R) * s.num + s.k) * SCB<FP4>;
      if (FP4) cp16(st + OAS + r * 16, src);
      else cp8(st + OAS + r * 8, src);
    }
  }
  const uint8_t* b = (s.second ? p.b[1] : p.b[0]) +
                     (static_cast<long long>(n0 / BN) * s.num + s.k) * (BN * (SB + SCB<FP4>));
#pragma unroll
  for (int i = 0; i < BN * SB / 16 / NTP; ++i) cp16(st + OB + 16 * (i * NTP + tid), b + 16 * (i * NTP + tid));
  if (tid < BN * SCB<FP4> / 16) cp16(st + OBS + 16 * tid, b + BN * SB + 16 * tid);
  if (FP4 && c == p.KB / SB - 1) {
#pragma unroll
    for (int i = 0; i < BM / NTP; ++i) {
      const int r = i * NTP + tid, R = row0 + r;
      if (R >= 0 && R < nrows) cp4(&sm.ts[r], p.ts + R);
    }
  }
}

struct Frag {
  uint32_t a[4][4], b[2][4], sa[2], sb;
};
template <bool FP4>
struct Scales {  // of the lane's two A rows, for GS stages
  uint32_t w[2][FP4 ? 4 : 2];
};

// k step ks (0 / 1) of a stage in st, the k-th of its segment, for the warp's 64 x 32 tile
template <bool FP4>
__device__ __forceinline__ void load_frag(Frag& f, Scales<FP4>& sc, const uint8_t* st, int ks, int mw, int nw, int lane,
                                          int k) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ldsm4(f.a[i], st + chunk(64 * mw + 16 * i + (lane & 15), 2 * ks + (lane >> 4)));
#pragma unroll
  for (int i = 0; i < 2; ++i)
    ldsm4(f.b[i], st + OB + chunk(32 * nw + 16 * i + (lane & 7) + 8 * (lane >> 4), 2 * ks + ((lane >> 3) & 1)));
  const int s = (lane >> 2) + 8 * (lane & 3);
  if (ks == 0 && k % GS<FP4> == 0) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint8_t* p = st + OAS + (64 * mw + 32 * i + s) * (FP4 ? 16 : 8);
      if constexpr (FP4) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        sc.w[i][0] = v.x; sc.w[i][1] = v.y; sc.w[i][2] = v.z; sc.w[i][3] = v.w;
      } else {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        sc.w[i][0] = v.x; sc.w[i][1] = v.y;
      }
    }
  }
  // FP4: the k step's 4 scales; FP8: the stage's two -> bytes 0, 1
  const auto pick = [&](const uint32_t* w) {
    if constexpr (FP4) return k & 1 ? w[2 + ks] : w[ks];
    else return (k & 2 ? w[1] : w[0]) >> (16 * (k & 1));
  };
  f.sa[0] = pick(sc.w[0]);
  f.sa[1] = pick(sc.w[1]);
  const uint8_t* ps = st + OBS + (32 * nw + s) * SCB<FP4>;
  f.sb = FP4 ? reinterpret_cast<const uint32_t*>(ps)[ks] : *reinterpret_cast<const uint16_t*>(ps);
}

template <bool FP4, int KS>
__device__ __forceinline__ void mma_frag(float (&d)[4][4][4], const Frag& f) {
#define TPF_MMA(M, N) \
  mma_bs<FP4, FP4 ? 0 : KS, (M) & 1, N>(d[M][N], f.a[M], &f.b[(N) >> 1][2 * ((N) & 1)], f.sa[(M) >> 1], f.sb)
#define TPF_ROW(M) TPF_MMA(M, 0); TPF_MMA(M, 1); TPF_MMA(M, 2); TPF_MMA(M, 3)
  TPF_ROW(0);
  TPF_ROW(1);
  TPF_ROW(2);
  TPF_ROW(3);
#undef TPF_ROW
#undef TPF_MMA
}

// Epi: static constexpr int HALO (rows of overlap at the tile's top); operator()(SmemGemm&, State&, int row0, int n0),
// called by the NTE epilogue threads when the tile (BF16, x row factor) is in sm.e. State lives as long as the thread.
// With FP32, store(row, column, y0, y1) takes the accumulators of two columns instead for the tiles where direct(n0), and
// sm.e stays empty.
template <bool FP4, class Epi>
__device__ __forceinline__ void gemm_loop(SmemGemm& sm, const Operands& p, const TileOrder& order, int rows,
                                          const Epi& epi) {
  constexpr int STEP = BM - Epi::HALO;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tiles = order.NM * order.NN, NS = p.KB / SB;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NST; ++i) {
      mbar_init(&sm.full[i], NTP);
      mbar_init(&sm.empty[i], NW);
    }
    mbar_init(&sm.e_full, NTC);
    mbar_init(&sm.e_free, NTE);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (warp >= NW + NWP) {
    typename Epi::State es;
    for (int tile = blockIdx.x, done = 0; tile < tiles; tile += gridDim.x, ++done) {
      const int2 t = order(tile);
      mbar_wait(&sm.e_full, done & 1);
      epi(sm, es, t.x * STEP - Epi::HALO, t.y * BN);
      mbar_arrive(&sm.e_free);
    }
    return;
  }
  if (warp >= NW) {
    int s = 0;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
      const int2 t = order(tile);
      const int n0 = t.y * BN, row0 = t.x * STEP - Epi::HALO;
      for (int c = 0; c < NS; ++c, ++s) {
        const int i = s % NST;
        if (s >= NST) mbar_wait(&sm.empty[i], (s / NST - 1) & 1);
        load_stage<FP4>(p, sm, i, row0, rows, n0, c);
        cp_arrive_noinc(&sm.full[i]);
      }
    }
    return;
  }
  const int mw = warp >> 2, nw = warp & 3, g = lane >> 2, q = lane & 3;
  int s = 0, done = 0;
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x, ++done) {
    const int2 t = order(tile);
    const int n0 = t.y * BN, row0 = t.x * STEP - Epi::HALO;
    float d[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) d[i][j][0] = d[i][j][1] = d[i][j][2] = d[i][j][3] = 0.f;
    Frag f0, f1;
    Scales<FP4> sc;
    mbar_wait(&sm.full[s % NST], (s / NST) & 1);
    load_frag<FP4>(f0, sc, sm.stage(s % NST), 0, mw, nw, lane, 0);
#pragma unroll 1
    for (int c = 0; c < NS; ++c, ++s) {
      load_frag<FP4>(f1, sc, sm.stage(s % NST), 1, mw, nw, lane, locate(p, c).k);
      if (lane == 0) mbar_arrive(&sm.empty[s % NST]);
      mma_frag<FP4, 0>(d, f0);
      if (c + 1 < NS) {
        mbar_wait(&sm.full[(s + 1) % NST], ((s + 1) / NST) & 1);
        load_frag<FP4>(f0, sc, sm.stage((s + 1) % NST), 0, mw, nw, lane, locate(p, c + 1).k);
      }
      mma_frag<FP4, 1>(d, f1);
    }
    if (done > 0) mbar_wait(&sm.e_free, (done - 1) & 1);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = 64 * mw + 16 * i + 8 * h + g, R = row0 + r;
        float f = 1.f;
        if (FP4) f = (R >= 0 && R < rows) ? __fmul_rn(sm.ts[r], p.gs) : 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float y0 = __fmul_rn(d[i][j][2 * h], f), y1 = __fmul_rn(d[i][j][2 * h + 1], f);
          const int c = 32 * nw + 8 * j + 2 * q;
          if constexpr (Epi::FP32) {
            if (epi.direct(n0)) {
              epi.store(R, n0 + c, y0, y1);
              continue;
            }
          }
          *reinterpret_cast<uint32_t*>(&sm.e[r][c]) = pack2(y0, y1);
        }
      }
    mbar_arrive(&sm.e_full);
  }
}

// one tile's work per thread in an epilogue: 8 columns x NR consecutive rows
constexpr int NR = BM * BN / 8 / NTE;
struct Slice {
  int c0, r0;
};
__device__ __forceinline__ Slice slice() {
  const int tid = threadIdx.x - NTC - NTP;
  return {8 * (tid & 15), NR * (tid >> 4)};
}

struct EpiBase {
  struct State {};
  static constexpr int HALO = 0;
  static constexpr bool FP32 = false;
};

struct EpiPlain : EpiBase {  // BF16 rows
  __nv_bfloat16* out;
  long long ldo;
  int rows, N;
  __device__ __forceinline__ void operator()(SmemGemm& sm, State&, int row0, int n0) const {
    const Slice s = slice();
    if (n0 + s.c0 >= N) return;
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      const int r = s.r0 + i, R = row0 + r;
      if (R >= rows) break;
      *reinterpret_cast<uint4*>(out + R * ldo + n0 + s.c0) = *reinterpret_cast<const uint4*>(&sm.e[r][s.c0]);
    }
  }
};

struct EpiS8 : EpiBase {  // INT8 rows in the first part of BF16 ones
  __nv_bfloat16* out;
  long long ldo;
  int rows, N;
  __device__ __forceinline__ void operator()(SmemGemm& sm, State&, int row0, int n0) const {
    const Slice s = slice();
#pragma unroll 1
    for (int i = 0; i < NR; ++i) {
      const int r = s.r0 + i, R = row0 + r;
      float y[8];
      unpack8(y, *reinterpret_cast<const uint4*>(&sm.e[r][s.c0]));
      store_s8(reinterpret_cast<uint8_t*>(out + R * ldo), N, n0 + s.c0, y, R < rows);
    }
  }
};

struct EpiFp32 : EpiBase {  // the accumulators
  static constexpr bool FP32 = true;
  float* out;
  long long ldo;
  int rows, N;
  __device__ __forceinline__ void store(int R, int col, float y0, float y1) const {
    if (R < rows && col < N) *reinterpret_cast<float2*>(out + R * ldo + col) = make_float2(y0, y1);
  }
  __device__ __forceinline__ bool direct(int) const { return true; }
  __device__ __forceinline__ void operator()(SmemGemm&, State&, int, int) const {}
};

struct EpiSplit : EpiBase {  // BF16 rows of the first N0 columns (a multiple of BN), the accumulators of the others
  static constexpr bool FP32 = true;
  EpiPlain first;
  EpiFp32 second;
  __device__ __forceinline__ bool direct(int n0) const { return n0 >= first.N; }
  __device__ __forceinline__ void store(int R, int col, float y0, float y1) const {
    second.store(R, col - first.N, y0, y1);
  }
  __device__ __forceinline__ void operator()(SmemGemm& sm, State& st, int row0, int n0) const {
    if (!direct(n0)) first(sm, st, row0, n0);
  }
};

struct EpiRelu2Mx8 : EpiBase {  // clamped ReLU^2 (with the BF16 rounding points of the activation), then MXFP8
  uint8_t* q;    // [rows][N] e4m3
  uint8_t* qs;   // [rows][N / 32] E8M0
  long long N;
  int rows;
  float clamp, inv_clamp;
  __device__ __forceinline__ void operator()(SmemGemm& sm, State&, int row0, int n0) const {
    const Slice s = slice();
#pragma unroll 1
    for (int i = 0; i < NR; ++i) {
      const int r = s.r0 + i, R = row0 + r;
      float y[8], am = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(&sm.e[r][s.c0 + 2 * j]);
        const float t0 = fmaxf(clamp * tanh_approx(bf_lo(w) * inv_clamp), 0.f);
        const float t1 = fmaxf(clamp * tanh_approx(bf_hi(w) * inv_clamp), 0.f);
        const uint32_t v = pack2(t0 * t0, t1 * t1);
        y[2 * j] = bf_lo(v);
        y[2 * j + 1] = bf_hi(v);
        am = fmaxf(am, fmaxf(y[2 * j], y[2 * j + 1]));
      }
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      if (R >= rows) continue;
      float inv;
      const uint32_t e8 = mx8_scale(am, inv);
      const uint32_t o0 = e4m3x2(y[0] * inv, y[1] * inv) | (e4m3x2(y[2] * inv, y[3] * inv) << 16);
      const uint32_t o1 = e4m3x2(y[4] * inv, y[5] * inv) | (e4m3x2(y[6] * inv, y[7] * inv) << 16);
      *reinterpret_cast<uint2*>(q + R * N + n0 + s.c0) = make_uint2(o0, o1);
      if ((threadIdx.x & 3) == 0) qs[R * (N / 32) + (n0 + s.c0) / 32] = static_cast<uint8_t>(e8);
    }
  }
};

// GDP input projection: width-4 causal conv + SiLU of the q / k / v columns with the rows above (3 halo rows per
// tile, conv states at sequence starts); q / k vectors (one 128-column tile each) L2-normalized and stored in INT8 +
// one FP32 scale; v in BF16; the gate columns stay raw. Row layout of out (NQK = q + k columns, a multiple of 128):
//   bytes [0, NQK): INT8 q / k; [NQK, NQK + NQK / 32): FP32 scales; columns [NQK, NQKV): BF16 v; [NQKV, N): gate.
// Raw rows needed later (the last 3 of each sequence, the 3 before a checkpoint) go to tail / cktail [seq][3][NQKV].
struct EpiGdp {
  static constexpr int HALO = 3;
  static constexpr bool FP32 = false;
  __nv_bfloat16* out;
  long long ldo;
  int rows, NQK, NQKV;
  const __nv_bfloat16* w;      // conv filters [NQKV][sw], 4 taps
  long long sw;
  const __nv_bfloat16* cs;     // conv states [row][column][slot]
  long long cs_row, cs_dim, cs_tok;
  const int* sidx;
  const uint8_t* has;
  const int* cu;
  int nseq;
  const int* ckoff;            // checkpoint offset per sequence (0: none), or null
  __nv_bfloat16* tail;
  __nv_bfloat16* cktail;
  float eps;

  struct State {  // the sequence of the thread's last row
    int n = 0, bos = 0, eos = 0;
  };

  __device__ __forceinline__ void operator()(SmemGemm& sm, State& st, int row0, int n0) const {
    const Slice s = slice();
    if (n0 >= NQKV) {  // gate
#pragma unroll
      for (int i = 0; i < NR; ++i) {
        const int r = s.r0 + i, R = row0 + r;
        if (r >= HALO && R < rows)
          *reinterpret_cast<uint4*>(out + R * ldo + n0 + s.c0) = *reinterpret_cast<const uint4*>(&sm.e[r][s.c0]);
      }
      return;
    }
    // rows of one thread are consecutive: keep the three previous ones (packed BF16)
    uint32_t x[4][4];
#pragma unroll
    for (int t = 0; t < 3; ++t) ld_row(x[t + 1], sm, s.r0 - 3 + t, s.c0);
    float cw[8][4];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint2 f = *reinterpret_cast<const uint2*>(w + static_cast<long long>(n0 + s.c0 + e) * sw);
      cw[e][0] = bf_lo(f.x); cw[e][1] = bf_hi(f.x); cw[e][2] = bf_lo(f.y); cw[e][3] = bf_hi(f.y);
    }
#pragma unroll 4
    for (int i = 0; i < NR; ++i) {
      const int r = s.r0 + i, R = row0 + r;
#pragma unroll
      for (int t = 0; t < 3; ++t)
#pragma unroll
        for (int j = 0; j < 4; ++j) x[t][j] = x[t + 1][j];
      ld_row(x[3], sm, r, s.c0);
      const bool on = r >= HALO && R < rows;
      if (on) {
        if (R < st.bos || R >= st.eos) find(st, R);
        if (R - st.bos < 3) {
#pragma unroll
          for (int t = 0; t < 3; ++t)
            if (R - 3 + t < st.bos) state_row(x[t], st.n, 3 - (st.bos - (R - 3 + t)), n0 + s.c0);
        }
        raw_rows(x[3], R, st.n, st.bos, st.eos, n0 + s.c0);
      }
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float a = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) a = __fmaf_rn(e & 1 ? bf_hi(x[t][e >> 1]) : bf_lo(x[t][e >> 1]), cw[e][t], a);
        acc[e] = a;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] *= 0.5f + 0.5f * tanh_approx(0.5f * acc[e]);
      if (n0 >= NQK) {
        if (on)
          *reinterpret_cast<uint4*>(out + R * ldo + n0 + s.c0) =
              make_uint4(pack2(acc[0], acc[1]), pack2(acc[2], acc[3]), pack2(acc[4], acc[5]), pack2(acc[6], acc[7]));
      } else {
        store_unit(acc, reinterpret_cast<uint8_t*>(out + R * ldo), n0, s.c0, on);
      }
    }
  }

  // one q / k row of 128 values, 8 per lane of a 16-lane group: INT8 with scale amax / 127, x 1 / (its L2 norm)
  __device__ __forceinline__ void store_unit(const float (&y)[8], uint8_t* base, int n0, int c0, bool on) const {
    float ss = 0.f, am = 1e-20f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      ss = __fmaf_rn(y[e], y[e], ss);
      am = fmaxf(am, fabsf(y[e]));
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      ss += __shfl_xor_sync(0xffffffffu, ss, o);
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    }
    const float inv = 127.f * rcpa(am);
    if (!on) return;
    *reinterpret_cast<uint2*>(base + n0 + c0) = make_uint2(s8x4(y, inv), s8x4(y + 4, inv));
    if (c0 == 0) *reinterpret_cast<float*>(base + NQK + n0 / 32) = am * (1.f / 127.f) * rsqrta(ss + eps);
  }

  __device__ __forceinline__ void find(State& st, int R) const {  // empty sequences have eos == bos
    if (R < st.bos) st.n = 0;
    while (true) {
      st.bos = __ldg(cu + st.n);
      st.eos = __ldg(cu + st.n + 1);
      if (R < st.eos || st.n + 1 >= nseq) break;
      ++st.n;
    }
  }

  static __device__ __forceinline__ void ld_row(uint32_t (&x)[4], const SmemGemm& sm, int r, int c0) {
    if (r < 0) {
      x[0] = x[1] = x[2] = x[3] = 0u;
      return;
    }
    const uint4 a = *reinterpret_cast<const uint4*>(&sm.e[r][c0]);
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
  }
  __device__ __forceinline__ void raw_rows(const uint32_t (&x)[4], int R, int n, int bos, int eos, int col) const {
    const uint4 a = make_uint4(x[0], x[1], x[2], x[3]);
    if (eos - R <= 3) *reinterpret_cast<uint4*>(tail + (3ll * n + 3 - (eos - R)) * NQKV + col) = a;
    if (ckoff != nullptr) {
      const int ck = __ldg(ckoff + n), k = R - (bos + ck - 3);
      if (ck > 0 && k >= 0 && k < 3) *reinterpret_cast<uint4*>(cktail + (3ll * n + k) * NQKV + col) = a;
    }
  }
  // the row 3 - slot tokens before sequence n: its conv state, zeros without one
  __device__ __forceinline__ void state_row(uint32_t (&x)[4], int n, int slot, int col) const {
    const long long row = __ldg(sidx + n);
    const bool h = __ldg(has + n) && row >= 0;
    const uint16_t* p = reinterpret_cast<const uint16_t*>(cs + row * cs_row + col * cs_dim + slot * cs_tok);
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = h ? p[2 * j * cs_dim] | (static_cast<uint32_t>(p[(2 * j + 1) * cs_dim]) << 16) : 0u;
  }
};

}  // namespace tpf
