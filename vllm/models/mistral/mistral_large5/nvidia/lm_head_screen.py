# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""lm_head on rotated weights, with a staged screen for the rows a decode step samples from.

With E[h h^T] of the hidden states and W^T W, a change of basis orders the columns of the head by their share of the
logits: `logits = (h B) (W F)^T`. The first 512 of 3072 columns tell for most tokens that they cannot be within
`cut` of the top logit; only the others read more columns (csrc_gb10/lmh). Tokens that remain have the same logits as
in the full product, all others get -inf. The margin of a token is SIGMAS standard deviations of its error, from the
weights and the inputs that are left out."""

import ctypes
import os

import torch
from safetensors.torch import load_file, save_file

from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.nvidia.small_gemm import GROUP, pack_codes, quantize

logger = init_logger(__name__)

COLS = 3072
# leading columns that get a second INT4 code for the rounding error of the first
RESIDUAL = 64
SIGMAS = 4.0
# half panels (256 columns) at which the stages end, by number of rows
STAGES = {4: (1, 2, 4, 12), 16: (3, 5, 12)}
MAX_ROWS = 16
# more rows than this take one read of all columns
MAX_SCREENED = 32
# for drafts: verification drops a token that the target finds this far below its top anyway (min_p 0.005 at T = 1)
DRAFT_CUT = 6.0

_LIB = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        path = os.path.join(os.path.dirname(__file__), "lmh", "_lmh_C.so")
        _LIB = ctypes.CDLL(path)
        if _LIB.lmh_abi() != 4:
            raise RuntimeError(f"{path} does not fit this version: run csrc_gb10/build.sh")
        vp, i = ctypes.c_void_p, ctypes.c_int
        ints = ctypes.POINTER(i)
        _LIB.lmh_full_launch.argtypes = [vp] * 8 + [i, ints, vp, i, i, vp]
        _LIB.lmh_screen_launch.argtypes = [vp] * 7 + [ints, i, vp, vp, vp, i, ints, ctypes.POINTER(ctypes.c_float),
                                                      vp, i, i, vp]
    return _LIB


def save_moment(path: str, moment: torch.Tensor, mean: torch.Tensor) -> None:
    """One triangle of the correlations in FP16, 9.5 MB, for `load_moment`."""
    scale = moment.diagonal().sqrt()
    low = torch.tril_indices(len(moment), len(moment), device=moment.device)
    correlation = (moment / scale / scale[:, None])[low[0], low[1]]
    stats = {"correlation": correlation.half(), "scale": scale.float(), "mean": mean.float()}
    save_file({k: v.cpu().contiguous() for k, v in stats.items()}, path)


def load_moment() -> tuple[torch.Tensor, torch.Tensor] | None:
    """E[h h^T] and E[h] of the hidden states before the lm_head, from the file VLLM_ML5_HEAD_SCREEN (scripts/
    make_head_moment.py). Without it the engine keeps its other lm_head."""
    path = os.environ.get("VLLM_ML5_HEAD_SCREEN", "")
    if not path:
        return None
    if not os.path.isfile(path):
        logger.info("no %s: lm_head without screen", path)
        return None
    _lib()
    stats = load_file(path)
    scale = stats["scale"].double()
    low = torch.tril_indices(len(scale), len(scale), device="cpu")
    moment = torch.zeros(len(scale), len(scale), dtype=torch.float64, device="cpu")
    moment[low[0], low[1]] = moment[low[1], low[0]] = stats["correlation"].double()
    return moment * scale * scale[:, None], stats["mean"]


def rotation(weight_moment: torch.Tensor, hidden_moment: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(F, B) with W F (h B)^T = W h^T, columns in falling order of their share of the logits."""
    e, u = torch.linalg.eigh(hidden_moment)
    e = e.clamp(min=e.max() * 1e-7)
    root, inverse = u * e.sqrt() @ u.T, u * e.rsqrt() @ u.T
    v = torch.linalg.eigh(root @ weight_moment @ root)[1].flip(1)
    return (root @ v).float(), (inverse @ v).float()


def pack_basis(basis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[3072, columns of x] -> 8-bit codes and their steps (layout: lmh_kernels.cu)."""
    m = basis.T.unflatten(1, (-1, GROUP))
    # the top byte of an FP16 behind its sign, rounded up: 256 * step
    steps = ((m.abs().amax(-1, keepdim=True) * (256 / 127)).half().view(torch.int16) >> 7) + 1
    codes = (m * 256 / (steps << 7).view(torch.half).float()).round().to(torch.int32) + 128
    # 64 columns, warp, column; 256 rows, 64 rows, block, half, lane, pair
    codes = codes.to(torch.uint8).view(48, 8, 8, 12, 4, 4, 2, 4, 2).permute(0, 3, 4, 1, 2, 7, 5, 6, 8)
    return codes.contiguous(), steps.to(torch.uint8).view(48, 8, 8, 12, 8).permute(0, 3, 1, 2, 4).contiguous()


def _masks(allow: torch.Tensor | None, allow_row: list[int] | None, s: int, rows: int) -> tuple:
    """The arguments allow, allow_words and allow_row of the launchers for the rows from s."""
    if allow is None:
        return None, 0, None
    return allow.data_ptr(), allow.shape[1], (ctypes.c_int * rows)(*allow_row[s : s + rows])


class RotatedHead:
    def __init__(self, weight: torch.Tensor, hidden_moment: torch.Tensor, hidden_mean: torch.Tensor):
        """weight: [vocab, 3072]; hidden_moment, hidden_mean: E[h h^T] and E[h] of the normed hidden states."""
        dev, self.vocab = torch.device("cuda", torch.cuda.current_device()), len(weight)
        parts = [(slice(s, s + 1024), weight[s : s + 1024]) for s in range(0, self.vocab, 1024)]
        moment = torch.zeros(COLS, COLS, dtype=torch.float64, device=dev)
        for _, part in parts:
            w = part.to(dev).float()
            moment += (w.T @ w).double()
        f, b = rotation(moment, hidden_moment.to(dev, torch.float64))
        largest = max(float((part.to(dev).float() @ f).abs().max()) for _, part in parts)
        f, b = f / (2 * largest), b * (2 * largest)  # the range of quantize
        mean = hidden_mean.to(dev).float() @ b
        kept = COLS - RESIDUAL
        self.basis, self.steps = pack_basis(torch.cat([b[:, :RESIDUAL], b[:, :kept]], 1))
        self.codes = torch.empty(6, self.vocab, 256, dtype=torch.uint8, device=dev)
        self.scales = torch.empty(6, self.vocab, 16, dtype=torch.uint8, device=dev)
        ends = sorted({e for v in STAGES.values() for e in v})
        offset = {e: torch.empty(self.vocab, device=dev) for e in ends}
        margin = {e: torch.zeros(self.vocab, device=dev) for e in ends}
        for at, part in parts:
            a = part.to(dev).float() @ f
            c0, s0, v0 = quantize(a[:, :RESIDUAL])
            c1, s1, v1 = quantize(a[:, :RESIDUAL] - v0)
            c2, s2, v2 = quantize(a[:, RESIDUAL:kept])
            self.codes[:, at] = pack_codes(torch.cat([c0, c1, c2], 1))
            self.scales[:, at] = torch.cat([s0, s1, s2], 1).view(-1, 6, 16).transpose(0, 1)
            a[:, :RESIDUAL] -= v0 + v1
            done = RESIDUAL
            for e in ends:
                upto = e * 256 - RESIDUAL
                a[:, done:upto] -= v2[:, done - RESIDUAL : upto - RESIDUAL]
                done = upto
                offset[e][at] = a @ mean
                if e != 12:
                    margin[e][at] = SIGMAS * (a - a.mean(0)).norm(dim=1)
        self.stat = {}
        for rows, stages in STAGES.items():
            steps = [offset[e] - (offset[p] if p else 0) for p, e in zip((None, *stages), stages)]
            self.stat[rows] = torch.stack([torch.stack([o, margin[e]], -1) for o, e in zip(steps, stages)]).half()
        self.offset = torch.stack([offset[12], margin[12]], -1).half()
        self.lists = torch.empty(3, self.vocab, dtype=torch.int32, device=dev)
        self.state = torch.empty(_lib().lmh_state_bytes(), dtype=torch.uint8, device=dev)
        self.tiles = torch.empty(64, COLS, dtype=torch.half, device=dev)

    def _weights(self) -> tuple[int, ...]:
        return tuple(t.data_ptr() for t in (self.codes, self.scales, self.basis, self.steps))

    def full(
        self, hidden: torch.Tensor, allow: torch.Tensor | None = None, allow_row: list[int] | None = None
    ) -> torch.Tensor:
        """FP32 logits [rows, vocab]; allow, allow_row: see `screened`."""
        out = torch.empty(len(hidden), self.vocab, device=hidden.device)
        for s in range(0, len(hidden), 64):
            rows = hidden[s : s + 64].bfloat16()
            rc = _lib().lmh_full_launch(
                *self._weights(), rows.data_ptr(), self.tiles.data_ptr(), self.offset.data_ptr(),
                *_masks(allow, allow_row, s, len(rows)), out[s:].data_ptr(), self.vocab, len(rows),
                torch.cuda.current_stream(hidden.device).cuda_stream)
            assert rc == 0, rc
        return out

    def screened(
        self, hidden: torch.Tensor, cut: list[float], allow: torch.Tensor | None = None,
        allow_row: list[int] | None = None,
    ) -> torch.Tensor:
        """The logits of `full` for all tokens within cut[r] of the top of row r, -inf for (most) others.

        allow: int32 bitmasks [masks, vocab / 32]; row r may only use the tokens of mask allow_row[r] (-1: all)."""
        n = len(hidden)
        if n > MAX_SCREENED:
            return self.full(hidden, allow, allow_row)
        out = torch.empty(n, self.vocab, device=hidden.device)
        i, f = ctypes.c_int, ctypes.c_float
        for s in range(0, n, MAX_ROWS):
            rows = hidden[s : s + MAX_ROWS].bfloat16()
            m = len(rows)
            key = next(k for k in STAGES if m <= k)
            ends = STAGES[key]
            rc = _lib().lmh_screen_launch(
                *self._weights(), rows.data_ptr(), self.tiles.data_ptr(), self.stat[key].data_ptr(),
                (i * len(ends))(*ends), len(ends), self.lists.data_ptr(), self.state.data_ptr(),
                *_masks(allow, allow_row, s, m), (f * m)(*cut[s : s + m]), out[s:].data_ptr(), self.vocab, m,
                torch.cuda.current_stream(hidden.device).cuda_stream)
            assert rc == 0, rc
        return out
