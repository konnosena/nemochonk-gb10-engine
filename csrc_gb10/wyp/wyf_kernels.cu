// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
// Gated DeltaProduct prefill behind the fused input projection (../tpf, EpiGdp) in one kernel: per (V half, head,
// sequence) block, the sequence's chunks of 64 Householder steps in order. With kn / qn the normalized keys and
// queries, S the state, G the summed gates of a chunk, L = beta exp(G_a - G_b) kn_a kn_b^T below the diagonal:
//   (I + L) vn = beta (v - exp(G) kn S^T)                            block forward substitution, 16 steps a block
//   out = (exp(Gq) qn S^T + M vn) scale,  M = exp(Gq - G) qn kn^T    masked to the steps up to the token
//   S <- exp(G_last) S + (exp(G_last - G) vn)^T kn
// and, for the output projection, the gated norm of out: y = w x / rms(x), x = out silu(gate), in MXFP8.
// Warps hand chunks on through rings of two stages in SMEM:
//   load    INT8 q / k, BF16 v and the logits from global memory (into registers, one chunk ahead of the ring), BF16
//           kn / qn and the scalars to the stage;
//   solve   -L below the diagonal blocks, the inverses of the 16 x 16 diagonal blocks of I + L, M;
//   value   the equations above for 16 V columns a warp, V along m: the FP32 accumulators of S and vn, rounded to BF16,
//           are the next MMA's A operand;
//   out     (one warp) the gated norm. The blocks of a head's two V halves are a cluster: they swap their sums of squares.
// The solve is done once per V half.
#include "../tpf/tpf_common.cuh"

namespace {
using namespace tpf;

constexpr int KD = 128, VD = 64, NH = 3, BT = 64;
constexpr int BV = 32;                  // V columns of a block
constexpr int QR = 24;                  // q rows of a stage (a chunk owns up to 22 tokens)
constexpr int VALUE = 0, SOLVE = 2, LOAD = 4, OUT = 6, NT = 7 * 32;  // first warps of the roles
constexpr int NST = 2;
constexpr int PF = 128, PG = 8;  // tokens between a chunk and its prefetch, tokens per prefetch

struct Prm {
  const uint8_t* q8;  // per row INT8 q [H][128], k [H][3][128], at byte q8s their FP32 scales; row stride s8 bytes
  long long s8, q8s;
  const __nv_bfloat16* v;  // [T][H][3][64]
  long long sv;
  const void* dec;
  long long sd;
  int dec_f32;
  const void* bl;
  long long sb;
  int bl_f32;
  const float *a_log, *dt_bias;
  float lb;
  int has_lb;
  float scale;
  __nv_bfloat16* out;  // [T][H][64], without the gated norm
  long long so;
  const __nv_bfloat16 *gate, *nw;  // [T][H][64], row stride sv; norm weight [H][64]
  float eps;
  uint8_t *y, *ys;  // or null: e4m3 [T][H][64], E8M0 [T][H][2]
  float* st;  // [rows][H][64][128]
  long long st_row, st_head;
  const int* sidx;
  const uint8_t* has;
  const int* cu;
  const int* ck;  // per sequence the chunk after which the state also goes to ckst, or -1
  float* ckst;
  long long ck_row, ck_head;
  int* claims;  // per PG tokens the last launch that prefetched them
  int launch, H;
};

struct __align__(16) Stage {
  __nv_bfloat16 k[BT][KD + 8];
  __nv_bfloat16 q[QR][KD + 8];
  __nv_bfloat16 v[BT][BV + 8];
  __nv_bfloat16 l[BT][BT + 8];  // -L, on the diagonal blocks (I + L)^-1
  __nv_bfloat16 m[BT][QR];      // M^T
  float g[BT], be[BT], bg[BT], ed[BT];  // G, beta, -beta exp(G), exp(G_last - G)
  float gq[QR], eq[QR];                 // Gq, exp(Gq)
  float el;                             // exp(G_last)
};

struct __align__(16) Out {
  __nv_bfloat16 x[QR][BV];
  float ss[QR];  // sums of squares of the head's other V half
};

struct __align__(16) Smem {
  Stage st[NST];
  Out out[NST];
  float d[4][16][17];  // diagonal blocks of L
  u64 loaded[NST], solved[NST], free[NST], out_full[NST], out_free[NST], ss_full[NST];
};

__device__ __forceinline__ float exp2a(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float expa(float x) { return exp2a(x * 1.4426950408889634f); }
__device__ __forceinline__ float ldf(const void* p, long long i, int f32) {
  return f32 ? static_cast<const float*>(p)[i] : __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
__device__ __forceinline__ void ldsm2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(su(p)));
}
__device__ __forceinline__ void ldsm2t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(su(p)));
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// two neighbouring accumulator tiles -> the A fragment with their columns along k
__device__ __forceinline__ void frag(uint32_t* a, const float* c0, const float* c1) {
  a[0] = pack2(c0[0], c0[1]);
  a[1] = pack2(c0[2], c0[3]);
  a[2] = pack2(c1[0], c1[1]);
  a[3] = pack2(c1[2], c1[3]);
}
__device__ __forceinline__ void zero(float* c) { c[0] = c[1] = c[2] = c[3] = 0.f; }

struct Seq {
  long long bos, row;
  int T, chunks, has;
};
struct Chunk {
  int s0, ta, nq;  // first step, first token, tokens whose last step is in the chunk
  __device__ Chunk(int c, int T) {
    s0 = c * BT;
    ta = s0 / NH;
    nq = max(min((s0 + BT - NH) / NH, T - 1) - ta + 1, 0);
  }
};

__device__ __forceinline__ void prefetch_l2(const void* p, int bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes));
}

__device__ __forceinline__ void load_loop(const Prm& p, const Seq& sq, Smem& sm, int iv, int h, int n_seq) {
  const int i = threadIdx.x - LOAD * 32, lane = i & 31;
  const float a = -expf(p.a_log[h]), dt = p.dt_bias[h];
  // DRAM -> L2: the first block that gets near a group of tokens asks for their rows, for all heads. So DRAM sees whole rows,
  // and the blocks behind catch up from L2.
  int* claims = p.claims + sq.bos / PG + n_seq;
  auto prefetch_group = [&](int g) {
    if (PG * g >= sq.T || atomicExch(claims + g, p.launch) == p.launch) return;
    for (long long r = sq.bos + PG * g; r < sq.bos + min(PG * (g + 1), sq.T); ++r) {
      prefetch_l2(p.q8 + r * p.s8, p.q8s + 4 * p.H * (1 + NH));
      prefetch_l2(p.v + r * p.sv, 2 * p.H * VD * (p.y != nullptr ? NH + 1 : NH));
    }
  };
  if (i < PF / PG) prefetch_group(i);
  for (int c = 0; c < sq.chunks; ++c) {
    const int g0 = (PF + c * BT / NH + PG - 1) / PG, g1 = (PF + (c + 1) * BT / NH + PG - 1) / PG;
    if (g0 + i < g1) prefetch_group(g0 + i);
    const Chunk ch(c, sq.T);
    const int s = ch.s0 + i, t = s / NH, j = s - NH * t, last = (ch.s0 + BT - 1) / NH - ch.ta;
    const bool valid = t < sq.T;
    const uint8_t* row = p.q8 + (sq.bos + (valid ? t : 0)) * p.s8;
    const int vec = p.H + h * NH + j;
    uint4 k[8], v[4], q[3];
    float qf[3];
#pragma unroll
    for (int e = 0; e < 8; ++e) k[e] = reinterpret_cast<const uint4*>(row + vec * KD)[e];
    const float kf = valid ? reinterpret_cast<const float*>(row + p.q8s)[vec] : 0.f;
    const uint4* vp = reinterpret_cast<const uint4*>(
        p.v + (sq.bos + (valid ? t : 0)) * p.sv + (h * NH + j) * VD + iv * BV);
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] = vp[e];
#pragma unroll
    for (int e = 0; e < 3; ++e) {
      const int r = (3 * i + e) >> 3;
      const uint8_t* qr = p.q8 + (sq.bos + ch.ta + min(r, max(ch.nq - 1, 0))) * p.s8;
      q[e] = reinterpret_cast<const uint4*>(qr + h * KD)[(3 * i + e) & 7];
      qf[e] = reinterpret_cast<const float*>(qr + p.q8s)[h];
    }
    const float bl = valid ? ldf(p.bl, (sq.bos + t) * p.sb + h * NH + j, p.bl_f32) : 0.f;
    const int tok = ch.ta + lane;  // the gates of the tokens that start in the chunk
    float g = 0.f;
    if (lane <= last && tok < sq.T && tok * NH >= ch.s0) {
      const float x = ldf(p.dec, (sq.bos + tok) * p.sd + h, p.dec_f32) + dt;
      g = a * (x <= 20.f ? log1pf(expf(x)) : x);
      if (p.has_lb) g = fmaxf(g, p.lb);
    }

    const int n = c % NST, use = c / NST;
    if (use > 0) mbar_wait(&sm.free[n], (use - 1) & 1);
    Stage& o = sm.st[n];
    auto unpack = [](__nv_bfloat16* dst, const uint4 u, float f) {
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      uint32_t y[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x[4];
        unpack4_s8(x, w[e]);
        y[2 * e] = pack2(x[0] * f, x[1] * f);
        y[2 * e + 1] = pack2(x[2] * f, x[3] * f);
      }
      reinterpret_cast<uint4*>(dst)[0] = make_uint4(y[0], y[1], y[2], y[3]);
      reinterpret_cast<uint4*>(dst)[1] = make_uint4(y[4], y[5], y[6], y[7]);
    };
#pragma unroll
    for (int e = 0; e < 8; ++e) unpack(&o.k[i][16 * e], k[e], kf);
#pragma unroll
    for (int e = 0; e < 3; ++e) unpack(&o.q[(3 * i + e) >> 3][16 * ((3 * i + e) & 7)], q[e], qf[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reinterpret_cast<uint4*>(o.v[i])[e] = v[e];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, g, d);
      if (lane >= d) g += y;
    }
    const float gs = __shfl_sync(0xffffffffu, g, t - ch.ta), gl = __shfl_sync(0xffffffffu, g, last);
    const float beta = valid ? 1.f / (1.f + expf(-bl)) : 0.f;
    o.g[i] = gs;
    o.be[i] = beta;
    o.bg[i] = -beta * expa(gs);
    o.ed[i] = valid ? expa(gl - gs) : 0.f;
    if (i < QR) {
      o.gq[i] = g;
      o.eq[i] = expa(g);
    }
    if (i == 0) o.el = expa(gl);
    mbar_arrive(&sm.loaded[n]);
  }
}

// first of the 3 token tiles of 8 that see steps of block A
template <int A>
constexpr int TQ = A < 2 ? 0 : A - 1;

template <int A>
__device__ __forceinline__ void solve_block(Stage& st, float (*d)[17], const Chunk& ch) {
  constexpr int NL = 2 * (A + 1), NM = 3 - TQ<A>;
  const int lane = threadIdx.x & 31, r8 = lane >> 2, q = lane & 3;
  const int br = (lane & 7) + 8 * (lane >> 4), bc = 8 * ((lane >> 3) & 1);
  float cl[NL][4], cm[NM][4];
#pragma unroll
  for (int i = 0; i < NL; ++i) zero(cl[i]);
#pragma unroll
  for (int i = 0; i < NM; ++i) zero(cm[i]);
#pragma unroll
  for (int ks = 0; ks < KD / 16; ++ks) {
    uint32_t a[4], b[4];
    ldsm4(a, &st.k[16 * A + (lane & 15)][16 * ks + 8 * (lane >> 4)]);
#pragma unroll
    for (int i = 0; i <= A; ++i) {
      ldsm4(b, &st.k[16 * i + br][16 * ks + bc]);
      mma(cl[2 * i], a, b);
      mma(cl[2 * i + 1], a, b + 2);
    }
#pragma unroll
    for (int i = 0; i < NM; i += 2) {
      if (i + 1 < NM) {
        ldsm4(b, &st.q[8 * (TQ<A> + i) + br][16 * ks + bc]);
        mma(cm[i], a, b);
        mma(cm[i + 1], a, b + 2);
      } else {
        ldsm2(b, &st.q[8 * (TQ<A> + i) + (lane & 7)][16 * ks + bc]);
        mma(cm[i], a, b);
      }
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int r = 16 * A + 8 * hh + r8;
    const float g = st.g[r], be = st.be[r];
#pragma unroll
    for (int i = 0; i < NL; ++i) {
      const int col = 8 * i + 2 * q;
      const float2 gc = *reinterpret_cast<const float2*>(&st.g[col]);
      const float y0 = cl[i][2 * hh] * expa(g - gc.x) * be, y1 = cl[i][2 * hh + 1] * expa(g - gc.y) * be;
      if (i < 2 * A) *reinterpret_cast<uint32_t*>(&st.l[r][col]) = pack2(-y0, -y1);
      else d[r & 15][col & 15] = y0, d[r & 15][(col & 15) + 1] = y1;
    }
#pragma unroll
    for (int i = 0; i < NM; ++i) {
      const int col = 8 * (TQ<A> + i) + 2 * q, seen = ch.s0 + r - NH * ch.ta - (NH - 1);  // first token: 3 t >= seen
      const float2 gc = *reinterpret_cast<const float2*>(&st.gq[col]);
      const float y0 = NH * col >= seen ? cm[i][2 * hh] * expa(gc.x - g) : 0.f;
      const float y1 = NH * (col + 1) >= seen ? cm[i][2 * hh + 1] * expa(gc.y - g) : 0.f;
      *reinterpret_cast<uint32_t*>(&st.m[r][col]) = pack2(y0, y1);
    }
  }
}

// (I + L)^-1 of diagonal block A0 (lanes 0 .. 15, a column each) and A1
__device__ __forceinline__ void invert(Stage& st, const float (*d)[17], int block) {
  const int l = threadIdx.x & 15;
  float x[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float y = i == l ? 1.f : 0.f;
#pragma unroll
    for (int j = 0; j < i; ++j) y = __fmaf_rn(-d[i][j], x[j], y);
    x[i] = y;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) st.l[16 * block + i][16 * block + l] = __float2bfloat16(x[i]);
}

__device__ __forceinline__ void solve_loop(const Seq& sq, Smem& sm) {
  const int warp = (threadIdx.x >> 5) - SOLVE, lane = threadIdx.x & 31;
  for (int c = 0; c < sq.chunks; ++c) {
    const int n = c % NST, use = c / NST;
    const Chunk ch(c, sq.T);
    Stage& st = sm.st[n];
    mbar_wait(&sm.loaded[n], use & 1);
    if (warp == 0) {
      solve_block<0>(st, sm.d[0], ch);
      solve_block<3>(st, sm.d[3], ch);
    } else {
      solve_block<1>(st, sm.d[1], ch);
      solve_block<2>(st, sm.d[2], ch);
    }
    __syncwarp();
    const int block = lane < 16 ? warp : 3 - warp;
    invert(st, sm.d[block], block);
    mbar_arrive(&sm.solved[n]);
  }
}

__device__ __forceinline__ void value_loop(const Prm& p, const Seq& sq, Smem& sm, int iv, int h, int n_seq) {
  const int warp = (threadIdx.x >> 5) - VALUE, lane = threadIdx.x & 31, r8 = lane >> 2, q = lane & 3;
  const int br = (lane & 7) + 8 * (lane >> 4), bc = 8 * ((lane >> 3) & 1);   // a B fragment along the rows of a matrix
  const int tr = (lane & 7) + 8 * ((lane >> 3) & 1), tc = 8 * (lane >> 4);   // and of its transpose
  const int v0 = BV * iv + 16 * warp + r8, ckc = p.ck[n_seq];
  float s[KD / 8][4];
  uint32_t sa[KD / 16][4];
  float* state = p.st + sq.row * p.st_row + h * p.st_head;
#pragma unroll
  for (int i = 0; i < KD / 8; ++i)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const float2 x = sq.has ? *reinterpret_cast<const float2*>(state + (v0 + 8 * hh) * KD + 8 * i + 2 * q)
                              : make_float2(0.f, 0.f);
      s[i][2 * hh] = x.x;
      s[i][2 * hh + 1] = x.y;
    }
  auto store_state = [&](float* dst) {
#pragma unroll
    for (int i = 0; i < KD / 8; ++i)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        *reinterpret_cast<float2*>(dst + (v0 + 8 * hh) * KD + 8 * i + 2 * q) = make_float2(s[i][2 * hh], s[i][2 * hh + 1]);
  };

  for (int c = 0; c < sq.chunks; ++c) {
    const int n = c % NST, use = c / NST;
    const Chunk ch(c, sq.T);
    const Stage& st = sm.st[n];
#pragma unroll
    for (int i = 0; i < KD / 16; ++i) frag(sa[i], s[2 * i], s[2 * i + 1]);
    mbar_wait(&sm.loaded[n], use & 1);

    // y = S kn^T, o = S qn^T
    float y[BT / 8][4], o[QR / 8][4];
#pragma unroll
    for (int i = 0; i < BT / 8; ++i) zero(y[i]);
#pragma unroll
    for (int i = 0; i < QR / 8; ++i) zero(o[i]);
#pragma unroll
    for (int ks = 0; ks < KD / 16; ++ks) {
      uint32_t b[4];
#pragma unroll
      for (int i = 0; i < BT / 16; ++i) {
        ldsm4(b, &st.k[16 * i + br][16 * ks + bc]);
        mma(y[2 * i], sa[ks], b);
        mma(y[2 * i + 1], sa[ks], b + 2);
      }
      ldsm4(b, &st.q[br][16 * ks + bc]);
      mma(o[0], sa[ks], b);
      mma(o[1], sa[ks], b + 2);
      ldsm2(b, &st.q[16 + (lane & 7)][16 * ks + bc]);
      mma(o[2], sa[ks], b);
    }

    // right-hand side: beta v - beta exp(G) y
#pragma unroll
    for (int i = 0; i < BT / 16; ++i) {
      uint32_t v[4];
      ldsm4t(v, &st.v[16 * i + 8 * (lane >> 4) + (lane & 7)][16 * warp + bc]);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 be = *reinterpret_cast<const float2*>(&st.be[16 * i + 8 * j + 2 * q]);
        const float2 bg = *reinterpret_cast<const float2*>(&st.bg[16 * i + 8 * j + 2 * q]);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          float* f = y[2 * i + j] + 2 * hh;
          f[0] = __fmaf_rn(f[0], bg.x, bf_lo(v[2 * j + hh]) * be.x);
          f[1] = __fmaf_rn(f[1], bg.y, bf_hi(v[2 * j + hh]) * be.y);
        }
      }
    }
    const float el = st.el;
#pragma unroll
    for (int i = 0; i < KD / 8; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[i][e] *= el;
#pragma unroll
    for (int i = 0; i < QR / 8; ++i) {
      const float2 eq = *reinterpret_cast<const float2*>(&st.eq[8 * i + 2 * q]);
      o[i][0] *= eq.x; o[i][1] *= eq.y; o[i][2] *= eq.x; o[i][3] *= eq.y;
    }

    mbar_wait(&sm.solved[n], use & 1);
#pragma unroll
    for (int i = 0; i < BT / 16; ++i) {
      float x[2][4];
      uint32_t a[4], b[4];
      zero(x[0]);
      zero(x[1]);
      frag(a, y[2 * i], y[2 * i + 1]);
      ldsm4(b, &st.l[16 * i + br][16 * i + bc]);
      mma(x[0], a, b);
      mma(x[1], a, b + 2);
      frag(a, x[0], x[1]);
#pragma unroll
      for (int j = i + 1; j < BT / 16; ++j) {
        ldsm4(b, &st.l[16 * j + br][16 * i + bc]);
        mma(y[2 * j], a, b);
        mma(y[2 * j + 1], a, b + 2);
      }
      if (i < 3) {  // token tiles 0, 1 or 1, 2
        const int t = i < 2 ? 0 : 1;
        ldsm4t(b, &st.m[16 * i + tr][8 * t + tc]);
        mma(o[t], a, b);
        mma(o[t + 1], a, b + 2);
      }
      if (i != 2) {
        ldsm2t(b, &st.m[16 * i + tr][16]);
        mma(o[2], a, b);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 ed = *reinterpret_cast<const float2*>(&st.ed[16 * i + 8 * j + 2 * q]);
        x[j][0] *= ed.x; x[j][1] *= ed.y; x[j][2] *= ed.x; x[j][3] *= ed.y;
      }
      frag(a, x[0], x[1]);
#pragma unroll
      for (int j = 0; j < KD / 16; ++j) {
        ldsm4t(b, &st.k[16 * i + tr][16 * j + tc]);
        mma(s[2 * j], a, b);
        mma(s[2 * j + 1], a, b + 2);
      }
    }
    mbar_arrive(&sm.free[n]);

    if (use > 0) mbar_wait(&sm.out_free[n], (use - 1) & 1);
#pragma unroll
    for (int i = 0; i < QR / 8; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        sm.out[n].x[8 * i + 2 * q + (e & 1)][16 * warp + r8 + 8 * (e >> 1)] = __float2bfloat16(o[i][e] * p.scale);
    mbar_arrive(&sm.out_full[n]);
    if (c == ckc) store_state(p.ckst + n_seq * p.ck_row + h * p.ck_head);
  }
  store_state(state);
}

__device__ __forceinline__ void out_loop(const Prm& p, const Seq& sq, Smem& sm, int iv, int h) {
  const int lane = threadIdx.x & 31, r8 = lane >> 2, c0 = 8 * (lane & 3), col = h * VD + iv * BV + c0;
  const bool norm = p.y != nullptr;
  float w[8];
  if (norm) unpack8(w, *reinterpret_cast<const uint4*>(p.nw + col));
  for (int c = 0; c < sq.chunks; ++c) {
    const int n = c % NST, use = c / NST;
    const Chunk ch(c, sq.T);
    Out& o = sm.out[n];
    uint4 z[QR / 8], u[QR / 8];
#pragma unroll
    for (int i = 0; i < QR / 8; ++i) {
      z[i] = make_uint4(0u, 0u, 0u, 0u);
      if (norm && 8 * i + r8 < ch.nq)
        z[i] = *reinterpret_cast<const uint4*>(p.gate + (sq.bos + ch.ta + 8 * i + r8) * p.sv + col);
    }
    mbar_wait(&sm.out_full[n], use & 1);
#pragma unroll
    for (int i = 0; i < QR / 8; ++i) u[i] = *reinterpret_cast<const uint4*>(&o.x[8 * i + r8][c0]);
    mbar_arrive(&sm.out_free[n]);
    if (!norm) {
#pragma unroll
      for (int i = 0; i < QR / 8; ++i)
        if (8 * i + r8 < ch.nq) *reinterpret_cast<uint4*>(p.out + (sq.bos + ch.ta + 8 * i + r8) * p.so + col) = u[i];
      continue;
    }
    float x[QR / 8][8], ss[QR / 8];
#pragma unroll
    for (int i = 0; i < QR / 8; ++i) {
      float g[8];
      unpack8(x[i], u[i]);
      unpack8(g, z[i]);
      ss[i] = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        x[i][e] *= g[e] * rcpa(1.f + expa(-g[e]));
        ss[i] = __fmaf_rn(x[i][e], x[i][e], ss[i]);
      }
      ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], 1);
      ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], 2);
      if (c0 == 0) store_at(&o.ss[8 * i + r8], iv ^ 1, ss[i]);
    }
    if (c0 == 0) mbar_arrive_at(&sm.ss_full[n], iv ^ 1);
    mbar_wait_cluster(&sm.ss_full[n], use & 1);
#pragma unroll
    for (int i = 0; i < QR / 8; ++i) {
      const float f = rsqrta((ss[i] + o.ss[8 * i + r8]) * (1.f / VD) + p.eps);
      float am = 0.f, inv;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        x[i][e] *= f * w[e];
        am = fmaxf(am, fabsf(x[i][e]));
      }
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      if (8 * i + r8 >= ch.nq) continue;
      const long long row = (sq.bos + ch.ta + 8 * i + r8) * p.H;
      const uint32_t e8 = mx8_scale(am, inv);
      const float(&v)[8] = x[i];
      *reinterpret_cast<uint2*>(p.y + row * VD + col) =
          make_uint2(e4m3x2(v[0] * inv, v[1] * inv) | (e4m3x2(v[2] * inv, v[3] * inv) << 16),
                     e4m3x2(v[4] * inv, v[5] * inv) | (e4m3x2(v[6] * inv, v[7] * inv) << 16));
      if (c0 == 0) p.ys[row * 2 + col / 32] = static_cast<uint8_t>(e8);
    }
  }
}

__global__ void __cluster_dims__(VD / BV, 1, 1) __launch_bounds__(NT, 1) wyf_kernel(const Prm p) {
  extern __shared__ __align__(16) uint8_t raw[];
  Smem& sm = *reinterpret_cast<Smem*>(raw);
  const int iv = blockIdx.x, h = blockIdx.y, n = blockIdx.z, warp = threadIdx.x >> 5;
  Seq sq;
  sq.bos = p.cu[n];
  sq.T = p.cu[n + 1] - p.cu[n];
  sq.row = p.sidx[n];
  sq.has = p.has[n];
  sq.chunks = (sq.T * NH + BT - 1) / BT;
  if (sq.row < 0 || sq.T <= 0) return;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < NST; ++i) {
      mbar_init(&sm.loaded[i], 64);
      mbar_init(&sm.solved[i], 64);
      mbar_init(&sm.free[i], 64);
      mbar_init(&sm.out_full[i], 64);
      mbar_init(&sm.out_free[i], 32);
      mbar_init(&sm.ss_full[i], 8);
    }
  }
  cluster_sync();
  if (warp >= OUT) out_loop(p, sq, sm, iv, h);
  else if (warp >= LOAD) load_loop(p, sq, sm, iv, h, n);
  else if (warp >= SOLVE) solve_loop(sq, sm);
  else value_loop(p, sq, sm, iv, h, n);
}

}  // namespace

extern "C" {

// out: the BF16 outputs; or, with y / ys, not written: the gated norm goes there
int wyf_smem() { return static_cast<int>(sizeof(Smem)); }

int wyf_launch(const void* q8, long long s8, long long q8s, const void* v, long long sv, const void* dec, long long sd,
               int dec_f32, const void* bl, long long sb, int bl_f32, const void* a_log, const void* dt_bias, float lb,
               int has_lb, float scale, void* out, long long so, const void* gate, const void* nw, float eps, void* y,
               void* ys, void* st, long long st_row, long long st_head,
               const void* sidx, const void* has, const void* cu, int N, const void* ck, void* ckst, long long ck_row,
               long long ck_head, void* claims, int launch, int H, void* stream) {
  static const cudaError_t attr =
      cudaFuncSetAttribute(wyf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Smem));
  if (attr != cudaSuccess) return 3;
  Prm p;
  p.q8 = static_cast<const uint8_t*>(q8); p.s8 = s8; p.q8s = q8s;
  p.v = static_cast<const __nv_bfloat16*>(v); p.sv = sv;
  p.dec = dec; p.sd = sd; p.dec_f32 = dec_f32;
  p.bl = bl; p.sb = sb; p.bl_f32 = bl_f32;
  p.a_log = static_cast<const float*>(a_log); p.dt_bias = static_cast<const float*>(dt_bias);
  p.lb = lb; p.has_lb = has_lb; p.scale = scale;
  p.out = static_cast<__nv_bfloat16*>(out); p.so = so;
  p.gate = static_cast<const __nv_bfloat16*>(gate); p.nw = static_cast<const __nv_bfloat16*>(nw); p.eps = eps;
  p.y = static_cast<uint8_t*>(y); p.ys = static_cast<uint8_t*>(ys);
  p.st = static_cast<float*>(st); p.st_row = st_row; p.st_head = st_head;
  p.sidx = static_cast<const int*>(sidx); p.has = static_cast<const uint8_t*>(has); p.cu = static_cast<const int*>(cu);
  p.ck = static_cast<const int*>(ck); p.ckst = static_cast<float*>(ckst); p.ck_row = ck_row; p.ck_head = ck_head;
  p.claims = static_cast<int*>(claims); p.launch = launch; p.H = H;
  wyf_kernel<<<dim3(VD / BV, H, N), NT, sizeof(Smem), static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

}  // extern "C"
