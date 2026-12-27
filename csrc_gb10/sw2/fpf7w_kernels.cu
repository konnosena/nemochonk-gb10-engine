// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Fused routed-expert prefill for large steps: v7 (fpf7_kernels.cu: formats, the two phases, skipped W2 rows) with 128
// slots per block, so W1 is read half as often. Same C interface; x comes from fpf7_xprep with two terms.
//
//   * One CTA per SM runs until no block is left. It takes blocks from a counter, in expert order, so blocks that
//     share an expert run together and share its weights in L2. While a block is in its last pass the loading warps
//     fetch the next one, and they load its x and first weights before phase 1 needs them.
//   * All 16 warps run MMAs in both phases, the last four also load. An MMA warp covers the four 16-row tiles of one
//     row half.
//   * The second x term covers only the 32 slots with the largest top-k weights of the block: the first tile of each
//     row half. So the rounding of a slot depends on the slots it shares a block with, also with RED = 0; the slot sort
//     does not fix their order.
//   * L2 holds far less written than read data. h lines are dropped (discard.L2) after their last read, instead of
//     being written back to DRAM.
//
// Why the rings cannot deadlock: a stage is loaded after the use of the stage RP (RS) before it, and used after its
// own load, so every wait is for an earlier stage. All 16 warps pass every stage, also those without a tile. Each slot
// is used an even number of times per block, so a block starts with the barrier phases of the first. No CTA waits for
// another one.
#include "fpf7_common.cuh"

namespace {

constexpr int BM = 128;                        // slots per block: two row halves of four 16-row tiles
constexpr int NW = 16, NT = NW * 32, NLW = 4;  // the last NLW warps also load
constexpr int MISC = 6144, ALL = SMEM_MAX - MISC;
// phase 1: x codes (384 B per row, the 16-byte units of a 128-byte line permuted by the row: conflict-free ldmatrix) of
// term 0 (BM rows) and term 1 (one tile per half), their scales as [12][rows] words, then a ring of RP stages = PS
// k-slices (512 B) + PS / 2 scale rows (64 B) of NG chunks
constexpr int NG = 4, PS = 4, PPC = 48 / PS, P1 = (PS * 512 + PS / 2 * 64) * NG, RP = 3;
constexpr int XR = BM + 32, XBYTES = XR * (384 + 48);
static_assert(XBYTES + RP * P1 <= ALL && PPC % (2 * RP) == 0, "layout");
// phase 2: three column passes (the fp32 accumulators of all columns do not fit the register file). A piece is one
// chunk: 64 rows x CB (row stride LD2) + 4 CB scales + [BM][32] h codes + [BM][4] h scales; a stage is two pieces
constexpr int NP = 3, CB = 384 / NP, LD2 = CB + 16, PSC = 64 * LD2, PH = PSC + 4 * CB, P2 = PH + BM * 36;
constexpr int NS = NCH / 2, NU = NP * NS, RS = 3;  // stages per pass, per block, in the ring
static_assert(RS * 2 * P2 <= ALL && NU % (2 * RS) == 0 && NW == 2 * CB / 16, "layout");

struct Rows {
  int slot[BM];  // -1: empty
  float rs[BM], tw[BM];
};
struct Misc {
  unsigned long long full1[RP], empty1[RP], full2[RS], empty2[RS], p1done, p2done, xfull;
  Rows rows[2];              // of the current and the next block
  uint32_t live[NCH][2][2];  // [chunk][32-k half][row half]
  int e[2], nt[2], blk;      // e < 0: no block left; nt: tiles in use
};
static_assert(sizeof(Misc) <= MISC, "Misc");
template <int V>
struct Int {
  static constexpr int value = V;
};
// f(Int<0>), f(Int<1>), ..., f(Int<N - 1>)
template <int N, int I0 = 0, class F>
__device__ __forceinline__ void unroll(F&& f) {
  if constexpr (I0 < N) {
    f(Int<I0>{});
    unroll<N, I0 + 1>(f);
  }
}

template <int D, int S>
__device__ __forceinline__ void cp16i(uint32_t dst, const uint8_t* src) {
  asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16;\n" ::"r"(dst), "l"(src), "n"(D), "n"(S) : "memory");
}
// N copies of 16 B, each DS / SS bytes after the last
template <int N, int DS, int SS, int D, int S>
__device__ __forceinline__ void cp16n(uint32_t dst, const uint8_t* src) {
  if constexpr (N > 0) {
    cp16i<D, S>(dst, src);
    cp16n<N - 1, DS, SS, D + DS, S + SS>(dst, src);
  }
}
// a value that the compiler keeps in a register
template <class T>
__device__ __forceinline__ T keep(T v) {
  if constexpr (sizeof(T) == 8)
    asm volatile("mov.b64 %0, %0;\n" : "+l"(v));
  else
    asm volatile("mov.b32 %0, %0;\n" : "+r"(v));
  return v;
}
template <class T>
__device__ __forceinline__ T lds(uint32_t p) {
  T v;
  if constexpr (sizeof(T) == 8)
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(p));
  else if constexpr (sizeof(T) == 4)
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(p));
  else
    asm volatile("ld.shared.b16 %0, [%1];\n" : "=h"(v) : "r"(p));
  return v;
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void discard_l2(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(p) : "memory");
}
__device__ __forceinline__ uint64_t evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(p));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(p));
}

// h of one block
struct HMem {
  uint8_t code[NCH][2][BM][16];  // [chunk][32-k half][row]
  uint8_t scale[NCH][BM][2][2];
};

// S4: packed W2 scales (unpack_s2)
template <int RED, int S4>
__global__ void __launch_bounds__(NT, 1) fpf7w_kernel(const __grid_constant__ Args a) {
  extern __shared__ __align__(128) uint8_t smem_buf[];
  uint8_t* const xsm = smem_buf + XR * 384;  // [12][XR] x scales
  uint8_t* const ring1 = smem_buf + XBYTES;
  Misc& ms = *reinterpret_cast<Misc*>(smem_buf + ALL);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int l1 = warp - (NW - NLW), ltid = tid - (NW - NLW) * 32;  // indices among the loading warps
  const int rh2 = warp & 1;                                        // row half of the MMAs of this warp
  const int nblk = *a.ntp / BM;
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < RP; ++i) {
      mbar_init(&ms.full1[i], NLW * 32);
      mbar_init(&ms.empty1[i], NW);
    }
#pragma unroll 1
    for (int i = 0; i < RS; ++i) {
      mbar_init(&ms.full2[i], NLW * 32);
      mbar_init(&ms.empty2[i], NW);
    }
    mbar_init(&ms.p1done, NW);
    mbar_init(&ms.p2done, NW);
    mbar_init(&ms.xfull, NLW * 32);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  HMem& hm = reinterpret_cast<HMem*>(a.scratch)[blockIdx.x];
  const uint32_t off1 = (128u - a.base1) * 0x01010101u, off2 = (128u - a.base2) * 0x01010101u;
  const uint64_t ph = evict_last(), pol = evict_first();

  // ---- the next block, by the loading warps, in steps of one global round trip each
  auto fetch = [&](int step, int buf) {
    Rows& r = ms.rows[buf];
    bar_sync(1, NLW * 32);
    if (step == 0) {
      if (ltid == 0) {
        const int b = atomicAdd(a.lock, 1);
        ms.blk = b;
        ms.e[buf] = b < nblk ? a.expert_ids[b] : -1;
      }
      return;
    }
    if (ms.e[buf] < 0) return;
    if (step == 1) {
      const int s = a.sorted_ids[ms.blk * BM + ltid];
      r.slot[ltid] = s < a.S ? s : -1;
    } else if (step == 2) {
      const int s = r.slot[ltid];
      r.tw[ltid] = s < 0 ? -HUGE_VALF : a.tw[s];
      r.rs[ltid] = s < 0 ? 0.f : a.rs[s / a.topk] * a.gu_mul;
    } else {
      // by falling weight, empty slots last; tiles are filled in the order 0, 4, 1, 5, ...
      const int s = r.slot[ltid];
      const float tw = r.tw[ltid], rs = r.rs[ltid];
      int rank = 0, nr = 0;
#pragma unroll 4
      for (int i = 0; i < BM; ++i) {
        rank += r.tw[i] > tw || (r.tw[i] == tw && i < ltid);
        nr += r.slot[i] >= 0;
      }
      bar_sync(1, NLW * 32);
      const int row = 16 * ((rank >> 4 & 1) * 4 + (rank >> 5)) + (rank & 15);
      r.slot[row] = s;
      r.rs[row] = rs;
      r.tw[row] = a.out_mul * (RED ? tw : 1.f);
      if (ltid == 0) ms.nt[buf] = (nr + 15) >> 4;
    }
  };
  // stage p of phase 1 (4 k-slices of NG chunks and their scales; w, sc: this warp's quarter) into slot p % RP
  const uint32_t d1w = cp_addr(ring1 + 512 * NG * l1 + 16 * lane, a.zero);
  const uint32_t d1s = cp_addr(ring1 + PS * 512 * NG + 32 * NG * l1 + 16 * lane, a.zero);
  auto load1 = [&](auto stage, const uint8_t* w, const uint8_t* sc) {
    constexpr int p = decltype(stage)::value, sl = p % RP, o = p >= PPC ? 1 : 0, k = p - o * PPC;
    cp16n<NG, 512, 512, sl * P1, PS * 32768 * k + 512 * NG * o>(d1w, w);
    if (lane < 2 * NG) cp16i<sl * P1, PS / 2 * 4096 * k + 64 * NG * o>(d1s, sc);
    cp_arrive_noinc(ms.full1 + sl);
  };
  auto src1 = [&](int e, const uint8_t*& w, const uint8_t*& sc) {
    w = a.w1 + static_cast<size_t>(e) * (48 * 32768) + 32768 * l1 + 16 * lane;
    sc = a.s1 + static_cast<size_t>(e) * (24 * 4096) + 4096 * (l1 >> 1) + 32 * NG * (l1 & 1) + 16 * lane;
  };
  // x and the first RP - 1 stages of the next block
  auto prime = [&](int buf) {
    bar_sync(1, NLW * 32);
    const int e = ms.e[buf];
    if (e >= 0) {
      const Rows& r = ms.rows[buf];
      const int nt = ms.nt[buf], nk = nt + min(nt, 2);  // 16-row tiles, tile-terms
      for (int i = ltid; i < nk * 16 * 36; i += NLW * 32) {
        const int k = i / 36, s = i - 36 * k, f = k >> 4, t = f >= nt, tl = t ? f - nt : f;
        const int rr = 16 * ((tl & 1) * 4 + (tl >> 1)) + (k & 15), d = t ? BM + 16 * tl + (k & 15) : rr;
        const int slot = r.slot[rr];
        const size_t row = static_cast<size_t>((slot < 0 ? r.slot[0] : slot) / a.topk) * 2 + t;
        if (s < 24)
          cp16(cp_addr(smem_buf + d * 384 + 16 * (s ^ (k & 7)), a.zero), a.xq + row * (H / 2) + 16 * s);
        else
          cp4(cp_addr(xsm + ((s - 24) * XR + d) * 4, a.zero), a.xs + row * 48 + 4 * (s - 24));
      }
    }
    __threadfence_block();
    cp_arrive_noinc(&ms.xfull);
    if (e >= 0) {
      const uint8_t *w, *sc;
      src1(e, w, sc);
      unroll<RP - 1>([&](auto P) { load1(P, w, sc); });
    }
  };
  if (l1 >= 0) {
    for (int i = 0; i < 4; ++i) fetch(i, 0);
    prime(0);
  }

#pragma unroll 1
  for (int it = 0;; ++it) {
    const int buf = it & 1;
    mbar_wait(&ms.xfull, buf);
    const int e = ms.e[buf];
    if (e < 0) return;
    const Rows& rows = ms.rows[buf];
    const int nmt = (ms.nt[buf] + 1 - rh2) >> 1;  // tiles of this warp

    // ================================================================== phase 1: h = relu2(x W1^T)
    // chunk group g1 (chunks g1, g1 + NG, ...), 32-n half nh, row half rh2
    auto phase1 = [&](auto full_half) {
      constexpr bool F = decltype(full_half)::value;  // all four tiles are in use
      const int nh = warp >> 1 & 1, g1 = warp >> 2;
      const uint32_t xb = keep(smem_u32(smem_buf) + 16 * 384 * 4 * rh2 + (lane & 15) * 384 +
                               16 * ((lane >> 4 ^ lane) & 7));
      const uint32_t xsl = keep(smem_u32(xsm) + (64 * rh2 + g + 8 * (q & 1)) * 4);
      const uint32_t wl = keep(smem_u32(ring1) + 512 * g1 + 16 * lane + 8 * nh);
      const uint32_t sl = keep(smem_u32(ring1) + PS * 512 * NG + 64 * g1 + 8 * g + 4 * nh);
      const uint8_t *w = nullptr, *sc = nullptr;
      if (l1 >= 0) src1(e, w, sc);
#pragma unroll 1
      for (int cc = 0; cc < NCH / NG; ++cc) {
        const int c = cc * NG + g1;
        float d[4][4][4];
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
          for (int t = 0; t < 4; ++t) d[m][t][0] = d[m][t][1] = d[m][t][2] = d[m][t][3] = 0.f;
        unroll<PPC>([&](auto P) {
          constexpr int p = decltype(P)::value, slot = p % RP, pn = p + RP - 1;  // pn: loaded into the slot freed last
          if (l1 >= 0 && (pn < PPC || cc + 1 < NCH / NG)) {
            mbar_wait(ms.empty1 + pn % RP, (pn / RP & 1) ^ 1);
            load1(Int<pn>{}, w, sc);
          }
          mbar_wait(ms.full1 + slot, p / RP & 1);
          const uint2 v0 = lds<uint2>(wl + slot * P1), v1 = lds<uint2>(wl + slot * P1 + 512 * NG);
          const uint2 v2 = lds<uint2>(wl + slot * P1 + 1024 * NG), v3 = lds<uint2>(wl + slot * P1 + 1536 * NG);
          const uint32_t s0 = mx2nv(lds<uint32_t>(sl + slot * P1), off1);
          const uint32_t s1 = mx2nv(lds<uint32_t>(sl + slot * P1 + 64 * NG), off1);
          const uint32_t b[4][2] = {{prmt(v0.x, v1.x, 0x6420u), prmt(v2.x, v3.x, 0x6420u)},
                                    {prmt(v0.x, v1.x, 0x7531u), prmt(v2.x, v3.x, 0x7531u)},
                                    {prmt(v0.y, v1.y, 0x6420u), prmt(v2.y, v3.y, 0x6420u)},
                                    {prmt(v0.y, v1.y, 0x7531u), prmt(v2.y, v3.y, 0x7531u)}};
          const uint32_t sf[4] = {prmt(s0, s1, 0x4400u), prmt(s0, s1, 0x5511u), prmt(s0, s1, 0x6622u),
                                  prmt(s0, s1, 0x7733u)};
          const uint32_t xl = (xb ^ (p % 4 * 32)) + p / 4 * 128;
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            if (!F && m >= nmt) break;
#pragma unroll
            for (int xt = 0; xt < (m == 0 ? 2 : 1); ++xt) {
              // term 1 of tile 4 rh2: rows BM + 16 rh2
              const uint32_t o = xt ? BM - 48 * rh2 : 0u;
              uint32_t af[4];
              ldsm_x4(af, xl + o * 384 + 16 * m * 384);
              const uint32_t sa = lds<uint32_t>(xsl + o * 4 + (p * XR + 16 * m) * 4);
#pragma unroll
              for (int t = 0; t < 4; ++t) mma_nv4(d[m][t], af, b[t][0], b[t][1], sa, sf[t]);
            }
          }
          if (!F) __syncwarp();  // else mma.sync did it: every lane is past its wait and its reads
          if (lane == 0) mbar_arrive(ms.empty1 + slot);
        });
        w += 512 * NG;
        sc += 64 * NG;
        // ---- h of rows g, g + 8 of every tile, k = 64 c + 32 nh + 8 t + 2 q + o
        uint32_t any = 0u;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (!F && m >= nmt) break;
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int rr = 64 * rh2 + 16 * m + 8 * rh + g;
            const float rs = rows.rs[rr];
            float v[4][2], am = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              v[t][0] = tanh_approx(d[m][t][2 * rh] * rs);
              v[t][1] = tanh_approx(d[m][t][2 * rh + 1] * rs);
              am = max3(am, v[t][0], v[t][1]);
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const uint32_t code = ue4m3_code(am * am * a.h_top6);
            const float iv = a.h_top * rcp(ue4m3_val(code));
            // signed squares; ReLU = clearing the nibbles with a sign bit
            auto y = [&](int t, int o) { return v[t][o] * fabsf(v[t][o]) * iv; };
            uint32_t w = e2m1x2(y(0, 0), y(1, 0)) | (e2m1x2(y(0, 1), y(1, 1)) << 8) |
                         (e2m1x2(y(2, 0), y(3, 0)) << 16) | (e2m1x2(y(2, 1), y(3, 1)) << 24);
            w &= ((w >> 3) & 0x11111111u) + 0x77777777u;
            st(hm.code[c][nh][rr] + 4 * q, w, ph);
            const uint32_t code2 = __shfl_xor_sync(0xffffffffu, code, 2);
            if (q == 0) st(hm.scale[c][rr][nh], static_cast<uint16_t>(code | (code2 << 8)), ph);
            any |= w;
          }
        }
        const uint32_t nz = any | (any >> 1) | (any >> 2);
        // nibble i -> bit 8 r + o: (0,0) (1,0) (0,1) (1,1) (2,0) (3,0) (2,1) (3,1)
        const uint32_t bits = (nz & 1u) | ((nz >> 4 & 1u) << 8) | ((nz >> 8 & 1u) << 1) | ((nz >> 12 & 1u) << 9) |
                              ((nz >> 16 & 1u) << 16) | ((nz >> 20 & 1u) << 24) | ((nz >> 24 & 1u) << 17) |
                              ((nz >> 28 & 1u) << 25);
        const uint32_t live = redux_or(bits << (2 * q));
        if (lane == 0) ms.live[c][nh][rh2] = live;
      }
    };
    if (nmt == 4)
      phase1(Int<1>{});
    else
      phase1(Int<0>{});
    __threadfence();
    __syncwarp();
    if (lane == 0) mbar_arrive(&ms.p1done);

    // ================================================================== phase 2: out = h W2^T
    // loads of stage u: rows 32 hk + lane (only those with a nonzero h in the block) and half of h of chunk
    // 2 (u % NS) + j
    const int hk = l1 & 1, j = l1 >> 1 & 1, row = 32 * hk + lane;
    const uint8_t *w = nullptr, *hc = nullptr, *sp = nullptr;
    // lanes 0..15: scales of k32 group hk, low- and high-nibble columns (S4: lanes 0..7, both in one byte); lanes
    // 16..31: scales of 64 h rows
    constexpr int S2_ROW = S4 ? 384 : 768;
    const bool ws = lane < 2 * CB / 16;
    const int hi = lane >> 3 & 1;
    const int sinc = ws ? 4 * S2_ROW : 2 * BM * 4;
    uint32_t dw = 0, dh = 0, ds = 0, lp = 0;
    auto load2 = [&](int u, int slot) {
      const uint32_t o = slot * 2 * P2;
      if (u >= 2 * NS + RS && (lane & 7) == 0) {  // last pass: every warp has used stage u - RS, drop its h codes
        for (int i = 0; i < BM / 32; ++i) discard_l2(hc - RS * 2 * BM * 32 + 512 * i);
      }
      const uint2 lv = lds<uint2>(lp);
      if ((lv.x | lv.y) >> lane & 1u) cp16n<CB / 16, 16, 16, 0, 0>(dw + o, w);
      cp16n<BM / 32, 1024, 512, 0, 0>(dh + o, hc);
      if (!S4 || !ws || !hi) cp16i<0, 0>(ds + o, sp);
      cp_arrive_noinc(ms.full2 + slot);
      w += 128 * 384, hc += 2 * BM * 32, sp += sinc, lp += 32;
      if (u % NS == NS - 1)  // the next column pass starts at the first chunk again
        w += CB - NS * 128 * 384, hc -= NS * 2 * BM * 32, sp += (ws ? CB : 0) - NS * sinc, lp -= NS * 32;
    };
    if (l1 >= 0) {
      w = a.w2 + (static_cast<size_t>(e) * I + 64 * j + row) * 384;
      hc = hm.code[j][hk][lane];
      sp = ws ? a.s2 + (static_cast<size_t>(e) * 128 + 2 * j + hk) * S2_ROW + 384 * hi + 16 * (lane & 7)
              : hm.scale[j][4 * (16 * hk + lane - 16)][0];
      const uint32_t base = cp_addr(smem_buf + j * P2, a.zero);
      dw = base + LD2 * row, dh = base + PH + 32 * lane + 16 * hk;
      ds = base + (ws ? PSC + CB * (2 * hk + hi) + 16 * (lane & 7) : PH + BM * 32 + 16 * (16 * hk + lane - 16));
      lp = smem_u32(ms.live[j][hk]);
      mbar_wait(&ms.p1done, buf);
      for (int u = 0; u < RS - 1; ++u) load2(u, u);
    }
    auto phase2 = [&](auto full_half) {
      constexpr bool F = decltype(full_half)::value;
      const int cg = warp >> 1;  // column group of the pass
      const uint32_t rb = keep(smem_u32(smem_buf) + LD2 * lane + 16 * cg);
      const uint32_t rs = keep(smem_u32(smem_buf) + PSC + 16 * cg + 2 * g);
      const uint32_t ra = keep(smem_u32(smem_buf) + PH + 2048 * rh2 + 32 * (lane & 15) + 16 * (lane >> 4));
      const uint32_t rf = keep(smem_u32(smem_buf) + PH + BM * 32 + 256 * rh2 + 4 * (g + 8 * (q & 1)));
      int slot = 0;
      uint32_t par = 0;
#pragma unroll 1
      for (int ps = 0; ps < NP; ++ps) {
        float acc[4][4][4];
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
          for (int t = 0; t < 4; ++t) acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f;
#pragma unroll 1
        for (int i = 0; i < NS; ++i) {
          if (l1 >= 0) {
            const int u = ps * NS + i, un = u + RS - 1, sn = slot == 0 ? RS - 1 : slot - 1;  // sn: the slot freed last
            if (un < NU) {
              mbar_wait(&ms.empty2[sn], slot == 0 ? par ^ 1u : par);
              load2(un, sn);
            }
            if (ps == NP - 1 && i % 8 == 0) fetch(i / 8, buf ^ 1);
          }
          mbar_wait(&ms.full2[slot], par);
          const uint32_t o = slot * 2 * P2;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            uint32_t b[4][2];
#pragma unroll
            for (int G = 0; G < 2; ++G) {
              uint32_t r[4];
              ldsm_x4_t(r, rb + o + j * P2 + 32 * G * LD2);
              const uint32_t pe = prmt(r[0], r[2], 0x6420u), qe = prmt(r[1], r[3], 0x6420u);
              const uint32_t po = prmt(r[0], r[2], 0x7531u), qo = prmt(r[1], r[3], 0x7531u);
              b[0][G] = bitsel(0x0F0F0F0Fu, pe, qe << 4);
              b[1][G] = bitsel(0x0F0F0F0Fu, po, qo << 4);
              b[2][G] = bitsel(0x0F0F0F0Fu, pe >> 4, qe);
              b[3][G] = bitsel(0x0F0F0F0Fu, po >> 4, qo);
            }
            // bytes: lo col, lo col + 1, hi col, hi col + 1 of k32 group 0 / 1
            auto sw = [&](int G) {
              const uint32_t p = rs + o + j * P2 + 2 * CB * G, lo = lds<uint16_t>(p);
              if constexpr (S4) return mx2nv(unpack_s2(lo), off2);
              return mx2nv(lo | (static_cast<uint32_t>(lds<uint16_t>(p + CB)) << 16), off2);
            };
            const uint32_t w0 = sw(0), w1 = sw(1);
            const uint32_t sf[4] = {prmt(w0, w1, 0x4400u), prmt(w0, w1, 0x5511u), prmt(w0, w1, 0x6622u),
                                    prmt(w0, w1, 0x7733u)};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              if (!F && m >= nmt) break;
              uint32_t af[4];
              ldsm_x4(af, ra + o + j * P2 + 512 * m);
              const uint32_t sfa = lds<uint32_t>(rf + o + j * P2 + 64 * m);
#pragma unroll
              for (int t = 0; t < 4; ++t) mma_nv4(acc[m][t], af, b[t][0], b[t][1], sfa, sf[t]);
            }
          }
          if (lane == 0) mbar_arrive(&ms.empty2[slot]);
          if (++slot == RS) slot = 0, par ^= 1u;
        }
        // ---- flush: columns 16 cg + 4 q + 0..3 of the pass and 384 + same, rows g, g + 8 of every tile
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int rr = 64 * rh2 + 16 * m + 8 * rh + g;
            const int sl = rows.slot[rr];
            if (sl < 0) continue;
            const float f = rows.tw[rr];
            __nv_bfloat16* o = a.out + static_cast<size_t>(RED ? sl / a.topk : sl) * a.ldo + CB * ps + 16 * cg + 4 * q;
            const float(*z)[4] = acc[m];
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
              const __nv_bfloat162 v0 = __floats2bfloat162_rn(z[2 * hi][2 * rh] * f, z[2 * hi + 1][2 * rh] * f);
              const __nv_bfloat162 v1 = __floats2bfloat162_rn(z[2 * hi][2 * rh + 1] * f, z[2 * hi + 1][2 * rh + 1] * f);
              const uint32_t x0 = *reinterpret_cast<const uint32_t*>(&v0), x1 = *reinterpret_cast<const uint32_t*>(&v1);
              void* p = o + 384 * hi;
              if constexpr (RED == 1) {
                asm volatile("red.global.add.noftz.L2::cache_hint.v2.bf16x2 [%0], {%1, %2}, %3;\n" ::"l"(p), "r"(x0),
                             "r"(x1), "l"(pol)
                             : "memory");
              } else {
                *reinterpret_cast<uint2*>(p) = make_uint2(x0, x1);
              }
            }
          }
      }
    };
    if (nmt == 4)
      phase2(Int<1>{});
    else
      phase2(Int<0>{});
    if (lane == 0) mbar_arrive(&ms.p2done);
    if (l1 >= 0) {
      mbar_wait(&ms.p2done, buf);
      prime(buf ^ 1);
    }
  }
}

template <int RED, int S4>
int launch_t(const Args& a, int nsm, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(fpf7w_kernel<RED, S4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) !=
        cudaSuccess)
      return 3;
    attr = true;
  }
  if (cudaMemsetAsync(a.lock, 0, 4, st) != cudaSuccess) return 4;
  fpf7w_kernel<RED, S4><<<nsm, NT, SMEM_MAX, st>>>(a);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

}  // namespace

extern "C" {

int fpf_abi() { return 2; }  // counts changes of the launch signature
int fpf7_bm() { return BM; }  // slots per align block

// size of the scratch buffer for a device with nslots SMs
long long fpf7_scratch_bytes(int nslots) { return lock_bytes(nslots) + static_cast<size_t>(nslots) * sizeof(HMem); }

// as in fpf7_kernels.cu. variant: bit 0 = atomics into [tokens, 768] (else [slots, 768]), bit 2 must be set; bit 1 and
// pf1 / pf2 have no effect here.
int fpf7_launch(int variant, const void* xq, const void* xs, const void* rs, int topk, const void* sorted_ids,
                const void* expert_ids, const void* ntp, const void* W1, const void* S1, const void* W2,
                const void* S2, int packed, int smax1, int smax2, const void* topk_weights, void* out,
                int ldo, int S, float clamp, int nblocks, int pf1, int pf2, void* scratch, int nslots, void* stream) {
  if (nblocks <= 0) return 0;
  if (!(variant & 4)) return 1;
  Args a;
  if (const int rc = set_args(a, variant, xq, xs, rs, topk, sorted_ids, expert_ids, ntp, W1, S1, W2, S2, packed, smax1,
                              smax2, topk_weights, out, ldo, S, clamp, pf1, pf2, scratch, nslots))
    return rc;
  const int nsm = min(nslots, nblocks);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (packed) return (variant & 1) ? launch_t<1, 1>(a, nsm, st) : launch_t<0, 1>(a, nsm, st);
  return (variant & 1) ? launch_t<1, 0>(a, nsm, st) : launch_t<0, 0>(a, nsm, st);
}

}  // extern "C"
