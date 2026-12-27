// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
//
// lm_head on rotated weights, with a staged screen for decode steps (host side: lm_head_screen.py).
//   x = h * basis,   logits[r, v] = sum_c x[r, c] * w[v, c],   c = 0 .. 3071 ordered by their share of the logits
//   codes  : uint8 [6, V, 256]  4-bit codes of 512 columns: two half panels of [4 lanes][8 words]; nibbles p and
//                               p + 4 of word w are the columns (2 l, 2 l + 1) + 8 (p % 2) of the 16-column block
//                               2 w + p / 2
//   scales : uint8 [6, V, 16]   one per 32 columns (scale_of in small_gemm.cuh)
//   basis  : uint8 [48][12][4][8][32][16]  8-bit codes: 64 columns of x, 256 rows of the basis, 64 of these, warp,
//                               lane, then [4 blocks of 16 rows][2 x 8][2]
//   steps  : uint8 [48][12][8][8][8]  the step of the codes, one per 32 rows of the basis
//   tiles  : FP16  [R][12][16][32][8]  x: 16 rows, half panel, 16-column block, then the A fragment of mma m16n8k16
//                               per lane
// A stage adds the columns of some half panels to the logits of its tokens. What it leaves out makes an error of about
// stat[v].y times the row's RMS input over these columns. A token stays only if in some row it can still be within
// cut[r] of the row's top logit.
#include <cuda_runtime.h>
#include "../small_gemm.cuh"

namespace {

constexpr int NT = 256, WARPS = NT / 32;
constexpr int GROUPS = 2;                 // groups of 16 tokens per warp
constexpr int WTOK = 16 * GROUPS;         // tokens per warp
constexpr int SLOTS = WARPS * WTOK;
constexpr int BLOCKS = 16;                // 16-column blocks per half panel
constexpr int HALVES = 12;                // half panels
constexpr int CHUNK = 64;                 // columns of x per CTA of the rotation
constexpr int CHUNKS = HALVES * 256 / CHUNK;
constexpr int STAGES = 4;

struct State {
  float energy[CHUNKS][16];               // per row: sum of the squares of a chunk of x
  int bound[STAGES][16];                  // per row: the best lower bound of its top logit, as an ordered int
  int count[STAGES];
};

struct Input {
  const uint32_t* hidden;                 // BF16 [rows, 3072]
  const uint8_t* basis;
  const uint8_t* steps;
};

struct Args {
  const uint8_t* codes;
  const uint8_t* scales;
  const uint4* tiles;
  const half2* stat;                      // of this stage: added offset, margin per RMS input left out
  const half2* prev_stat;
  const int* list;                        // tokens of this stage
  int* next;
  State* state;
  const uint32_t* allow;                  // token bitmasks
  float* out;
  int V, rows, h0, h1, stage, allow_words;
  int allow_row[64];                      // bitmask row of a logits row, or -1
  float cut[16];
};

__device__ __forceinline__ int to_ordered(float f) {
  const int b = __float_as_int(f);
  return b >= 0 ? b : b ^ 0x7fffffff;
}
__device__ __forceinline__ float from_ordered(int b) { return __int_as_float(b >= 0 ? b : b ^ 0x7fffffff); }

// The tiles of x = h * basis, and the energies of the first 16 rows.
__global__ void __launch_bounds__(NT) lmh_rotate_kernel(const Input in, int rows, uint4* tiles, State* state) {
  __shared__ uint4 smem[2][BLOCKS][32];
  __shared__ float sq[NT / 4][2];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, rr = lane >> 2;
  const int chunk = blockIdx.x, tile = blockIdx.y;

  // 256 rows of the basis at a time: the A fragments of h, the codes and the steps
  auto load = [&](int k, uint4 (&a)[2], uint4 (&code)[4], uint2& step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      a[i] = a_fragment(in.hidden, HALVES * 128, rows, 16 * tile, k * 256 + (warp + 8 * i) * 16, lane);
    }
    const uint4* c = reinterpret_cast<const uint4*>(in.basis) + ((size_t)chunk * HALVES + k) * 4 * NT + tid;
#pragma unroll
    for (int i = 0; i < 4; ++i) code[i] = __ldg(c + i * NT);
    step = __ldg(reinterpret_cast<const uint2*>(in.steps) + (chunk * HALVES + k) * CHUNK + warp * 8 + rr);
  };
  auto store = [&](int k, const uint4 (&a)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) smem[k & 1][warp + 8 * i][lane] = a[i];
  };

  uint4 a[2], code[4], next_code[4];
  uint2 step, next_step;
  load(0, a, code, step);
  store(0, a);
  __syncthreads();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < HALVES; ++k) {
    if (k + 1 < HALVES) load(k + 1, a, next_code, next_step);
#pragma unroll
    for (int b = 0; b < BLOCKS; ++b) {
      const uint4 c4 = code[b >> 2];
      const uint32_t c = (b & 3) == 0 ? c4.x : (b & 3) == 1 ? c4.y : (b & 3) == 2 ? c4.z : c4.w;
      const uint32_t s2 = (((b < 8 ? step.x : step.y) >> (8 * ((b >> 1) & 3))) & 0xffu) * 0x00800080u;
      const half2 zero = __hmul2(as_half2(s2), __float2half2_rn(-1.5f));
      uint32_t w[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {  // 1 + code / 256 as FP16
        const uint32_t two = c >> (16 * i), f = ((two & 0xffu) << 2) | ((two & 0xff00u) << 10) | 0x3C003C00u;
        w[i] = bits(__hfma2(as_half2(f), as_half2(s2), zero));
      }
      mma(acc, smem[k & 1][b][lane], w[0], w[1]);
    }
    if (k + 1 < HALVES) store(k + 1, a);
#pragma unroll
    for (int i = 0; i < 4; ++i) code[i] = next_code[i];
    step = next_step;
    __syncthreads();
  }

  // the C fragment (rows rr and rr + 8, columns 2 q and 2 q + 1 of the warp) is half an A fragment of the tiles
  uint32_t* out = reinterpret_cast<uint32_t*>(
      tiles + (((size_t)tile * HALVES + chunk / 4) * BLOCKS + (chunk & 3) * 4 + (warp >> 1)) * 32 + lane);
  float s[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    out[i + 2 * (warp & 1)] = bits(__floats2half2_rn(acc[2 * i], acc[2 * i + 1]));
    s[i] = acc[2 * i] * acc[2 * i] + acc[2 * i + 1] * acc[2 * i + 1];
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) s[i] += __shfl_xor_sync(0xffffffffu, s[i], o);
  }
  if (tile || !state) return;
  if (q == 0) {
    sq[warp * 8 + rr][0] = s[0];
    sq[warp * 8 + rr][1] = s[1];
  }
  __syncthreads();
  if (tid < 16) {
    float e = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) e += sq[w * 8 + (tid & 7)][tid >> 3];
    state->energy[chunk][tid] = e;
  }
}

template <int R>
struct __align__(16) Smem {
  uint4 x[2][R][BLOCKS][32];
  int tok[SLOTS];
  float best[WARPS][16];
  float bound[16];
  float rms[2][16];                       // of the inputs after the previous and after this stage
  int kept[WARPS];
};

// FIRST: all tokens, logits start at 0; otherwise the tokens of the list. LAST: no screen after the stage.
template <int R, bool FIRST, bool LAST>
__global__ void __launch_bounds__(NT) lmh_stage_kernel(const Args p) {
  __shared__ Smem<R> sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, rr = lane >> 2;
  const int base = blockIdx.x * SLOTS, V = p.V;
  int n = min(SLOTS, (FIRST ? V : p.state->count[p.stage - 1]) - base);
  if (n <= 0) return;

  if (!LAST || !FIRST) {
    if (tid < 32) {
      const int from = (tid < 16 ? p.h0 : p.h1) * (CHUNKS / HALVES);
      float s = 0.f;
      for (int c = from; c < CHUNKS; ++c) s += p.state->energy[c][tid & 15];
      sm.rms[tid >> 4][tid & 15] = sqrtf(s / max(CHUNK * (CHUNKS - from), 1));
    }
    __syncthreads();
  }

  if (!FIRST) {  // the bounds are final now: drop what they exclude
    bool keep = false;
    const int v = tid < n ? p.list[base + tid] : 0;
    if (tid < n) {
      const float margin = __half2float(p.prev_stat[v].y);
      for (int r = 0; r < p.rows; ++r) {
        keep |= p.out[(size_t)r * V + v] + margin * sm.rms[0][r] >=
                from_ordered(p.state->bound[p.stage - 1][r]) - p.cut[r];
      }
      if (!keep) {
        for (int r = 0; r < p.rows; ++r) p.out[(size_t)r * V + v] = -INFINITY;
      }
    }
    const unsigned bal = __ballot_sync(0xffffffffu, keep);
    if (lane == 0) sm.kept[warp] = __popc(bal);
    __syncthreads();
    int before = 0;
    n = 0;
    for (int w = 0; w < WARPS; ++w) {
      if (w < warp) before += sm.kept[w];
      n += sm.kept[w];
    }
    if (keep) sm.tok[before + __popc(bal & ((1u << lane) - 1))] = v;
    __syncthreads();
  }
  auto token = [&](int s) { return FIRST ? base + s : sm.tok[s]; };

  constexpr int TILES = 2 * GROUPS;
  float acc[R][TILES][4];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < TILES; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[r][t][i] = 0.f;

  constexpr int XV = R * BLOCKS * 32 / NT;  // 16-byte vectors of an x tile per thread
  auto x_tile = [&](int h, uint4 (&v)[XV]) {
#pragma unroll
    for (int i = 0; i < XV; ++i) {
      const int at = i * NT + tid, r = at / (BLOCKS * 32);
      v[i] = p.tiles[((size_t)r * HALVES + h) * BLOCKS * 32 + at % (BLOCKS * 32)];
    }
  };
  auto x_store = [&](int h, const uint4 (&v)[XV]) {
#pragma unroll
    for (int i = 0; i < XV; ++i) (&sm.x[h & 1][0][0][0])[i * NT + tid] = v[i];
  };
  uint4 xv[XV];
  x_tile(p.h0, xv);
  x_store(p.h0, xv);
  __syncthreads();

  for (int h = p.h0; h < p.h1; ++h) {
    if (h + 1 < p.h1) x_tile(h + 1, xv);
    uint4 code[TILES][2];
    uint2 scale[TILES];
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      const int s = warp * WTOK + t * 8 + rr;
      code[t][0] = code[t][1] = make_uint4(0, 0, 0, 0);
      scale[t] = make_uint2(0, 0);
      if (s < n) {
        const size_t row = (size_t)(h >> 1) * V + token(s);
        const uint4* c = reinterpret_cast<const uint4*>(p.codes + row * 256 + (h & 1) * 128) + 2 * q;
        code[t][0] = __ldg(c);
        code[t][1] = __ldg(c + 1);
        scale[t] = __ldg(reinterpret_cast<const uint2*>(p.scales + row * 16) + (h & 1));
      }
    }
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      uint32_t b[TILES][4];
#pragma unroll
      for (int t = 0; t < TILES; ++t) {
        const uint4 c4 = code[t][w >> 2];
        const uint32_t c = (w & 3) == 0 ? c4.x : (w & 3) == 1 ? c4.y : (w & 3) == 2 ? c4.z : c4.w;
        b_fragments(c, scale_of((w < 4 ? scale[t].x : scale[t].y) >> (8 * (w & 3))), b[t]);
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const uint4 a = sm.x[h & 1][r][2 * w + k][lane];
#pragma unroll
          for (int t = 0; t < TILES; ++t) {
            mma(acc[r][t], a, b[t][2 * k], b[t][2 * k + 1]);
          }
        }
      }
    }
    if (h + 1 < p.h1) x_store(h + 1, xv);
    __syncthreads();
  }

  // the C fragment: rows rr and rr + 8, tokens 2 q and 2 q + 1 of each tile
  float margin[TILES][2], best[2] = {-INFINITY, -INFINITY};
  int v[TILES][2];
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int s = warp * WTOK + t * 8 + 2 * q + e;
      v[t][e] = s < n ? token(s) : -1;
      if (v[t][e] < 0) continue;
      const half2 st = p.stat[v[t][e]];
      margin[t][e] = __half2float(st.y);
#pragma unroll
      for (int i = 0; i < 2 * R; ++i) {
        const int r = 8 * i + rr;
        if (r >= p.rows) continue;
        float& l = acc[i >> 1][t][2 * (i & 1) + e];
        l += __half2float(st.x);
        if (!FIRST) l += p.out[(size_t)r * V + v[t][e]];
        if (FIRST && p.allow_row[r] >= 0) {
          const uint32_t bits = p.allow[(size_t)p.allow_row[r] * p.allow_words + (v[t][e] >> 5)];
          if (!((bits >> (v[t][e] & 31)) & 1)) l = -INFINITY;
        }
        if (LAST) p.out[(size_t)r * V + v[t][e]] = l;
        else best[i] = fmaxf(best[i], l - margin[t][e] * sm.rms[1][r]);
      }
    }
  }
  if (LAST) return;

  if constexpr (!LAST) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int o = 1; o < 4; o <<= 1) best[i] = fmaxf(best[i], __shfl_xor_sync(0xffffffffu, best[i], o));
      if (q == 0) sm.best[warp][8 * i + rr] = best[i];
    }
    __syncthreads();
    if (tid < p.rows) {
      float m = sm.best[0][tid];
      for (int w = 1; w < WARPS; ++w) m = fmaxf(m, sm.best[w][tid]);
      const int mine = to_ordered(m), old = atomicMax(&p.state->bound[p.stage][tid], mine);
      sm.bound[tid] = from_ordered(max(mine, old)) - p.cut[tid];
    }
    __syncthreads();
    unsigned kept = 0;  // tokens of this warp that stay
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        bool keep = false;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = 8 * i + rr;
          if (v[t][e] >= 0 && r < p.rows) keep |= acc[0][t][2 * i + e] + margin[t][e] * sm.rms[1][r] >= sm.bound[r];
        }
        const unsigned bal = __ballot_sync(0xffffffffu, keep);
#pragma unroll
        for (int l = 0; l < 4; ++l) kept |= ((bal & (0x11111111u << l)) != 0 ? 1u : 0u) << (8 * t + 2 * l + e);
        const bool stays = (bal & (0x11111111u << q)) != 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = 8 * i + rr;
          if (v[t][e] >= 0 && r < p.rows) {
            p.out[(size_t)r * V + v[t][e]] = stays ? acc[0][t][2 * i + e] : -INFINITY;
          }
        }
      }
    }
    if (kept) {
      int at = lane == 0 ? atomicAdd(&p.state->count[p.stage], __popc(kept)) : 0;
      at = __shfl_sync(0xffffffffu, at, 0);
      if ((kept >> lane) & 1) p.next[at + __popc(kept & ((1u << lane) - 1))] = token(warp * WTOK + lane);
    }
  }
}

void launch_rotate(const void* hidden, const void* basis, const void* steps, int rows, void* tiles, State* state,
                   cudaStream_t stream) {
  const Input in{static_cast<const uint32_t*>(hidden), static_cast<const uint8_t*>(basis),
                 static_cast<const uint8_t*>(steps)};
  lmh_rotate_kernel<<<dim3(CHUNKS, (rows + 15) / 16), NT, 0, stream>>>(in, rows, static_cast<uint4*>(tiles), state);
}

void set_masks(Args& a, const void* allow, int words, const int* rows) {
  a.allow = static_cast<const uint32_t*>(allow);
  a.allow_words = words;
  for (int r = 0; r < a.rows; ++r) a.allow_row[r] = allow ? rows[r] : -1;
}

template <int R, bool FIRST, bool LAST>
int launch(const Args& a, cudaStream_t stream) {
  lmh_stage_kernel<R, FIRST, LAST><<<(a.V + SLOTS - 1) / SLOTS, NT, 0, stream>>>(a);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}  // namespace

extern "C" {

int lmh_abi() { return 4; }
int lmh_state_bytes() { return sizeof(State); }

// All logits of up to 64 rows. hidden: BF16 [rows, 3072]; tiles: space for up to 4 tiles of 96 KB; stat: the offsets of
// all columns; allow: bitmasks of `allow_words` words, row r gets -inf for the tokens that mask allow_row[r] (-1: none)
// lacks.
int lmh_full_launch(const void* codes, const void* scales, const void* basis, const void* steps, const void* hidden,
                    void* tiles, const void* stat, const void* allow, int allow_words, const int* allow_row, void* out,
                    int V, int rows, void* stream) {
  Args a{};
  a.codes = static_cast<const uint8_t*>(codes);
  a.scales = static_cast<const uint8_t*>(scales);
  a.tiles = static_cast<const uint4*>(tiles);
  a.stat = static_cast<const half2*>(stat);
  a.out = static_cast<float*>(out);
  a.V = V;
  a.rows = rows;
  a.h1 = HALVES;
  auto s = static_cast<cudaStream_t>(stream);
  if (rows < 1 || rows > 64) return 1;
  set_masks(a, allow, allow_words, allow_row);
  launch_rotate(hidden, basis, steps, rows, tiles, nullptr, s);
  if (rows <= 16) return launch<1, true, true>(a, s);
  return rows <= 32 ? launch<2, true, true>(a, s) : launch<4, true, true>(a, s);
}

// Logits of up to 16 rows for every token that can be within cut[r] of the top of row r, -inf for the others.
// ends: the half panel at which each stage ends (the last one: 12); stat: [stages, V] of (offset, margin);
// lists: int32 [stages - 1, V].
int lmh_screen_launch(const void* codes, const void* scales, const void* basis, const void* steps, const void* hidden,
                      void* tiles, const void* stat, const int* ends, int stages, void* lists, void* state,
                      const void* allow, int allow_words, const int* allow_row, const float* cut, void* out, int V,
                      int rows, void* stream) {
  if (rows < 1 || rows > 16 || stages < 2 || stages > STAGES || ends[stages - 1] != HALVES) return 1;
  auto s = static_cast<cudaStream_t>(stream);
  Args a{};
  a.codes = static_cast<const uint8_t*>(codes);
  a.scales = static_cast<const uint8_t*>(scales);
  a.tiles = static_cast<const uint4*>(tiles);
  a.state = static_cast<State*>(state);
  a.out = static_cast<float*>(out);
  a.V = V;
  a.rows = rows;
  for (int r = 0; r < rows; ++r) a.cut[r] = cut[r];
  set_masks(a, allow, allow_words, allow_row);
  launch_rotate(hidden, basis, steps, rows, tiles, a.state, s);
  cudaMemsetAsync(a.state->bound, 0x80, sizeof(State::bound), s);
  cudaMemsetAsync(a.state->count, 0, sizeof(State::count), s);
  int rc = 0;
  for (int k = 0; k < stages && !rc; ++k) {
    a.stage = k;
    a.h0 = k ? ends[k - 1] : 0;
    a.h1 = ends[k];
    a.prev_stat = a.stat;
    a.stat = static_cast<const half2*>(stat) + (size_t)k * V;
    a.list = static_cast<const int*>(lists) + (size_t)max(k - 1, 0) * V;
    a.next = static_cast<int*>(lists) + (size_t)k * V;
    rc = k == 0            ? launch<1, true, false>(a, s)
         : k + 1 < stages ? launch<1, false, false>(a, s)
                          : launch<1, false, true>(a, s);
  }
  return rc;
}
}
