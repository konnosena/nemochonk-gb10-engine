# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Prefill GEMMs of the trunk that end in the work of the next pass (kernels: csrc_gb10/tpf).

They take inputs that arrive pre-quantized (VLLM_ML5_WIDE_HQ=1) and run from MIN_TOKENS rows on, where the prefill
twins (trunk_mx8.py) would; smaller calls and mixed batches keep the existing path. They never run in a CUDA graph: the
GDP input projection reads the step's sequence table, and a replay would use the one of the captured step.

VLLM_ML5_GDP_FUSE_IN=1 (default off): the GDP input projection of a prefill-only batch also does the causal conv, the
SiLU and the L2 norms of q / k and stores q / k as INT8 + one FP32 scale per 128-value vector, v post-conv in BF16. The
WY prep and recurrence kernels then read 1/2 of the q / k bytes, once instead of twice, and skip conv and norms. The raw
projections (the conv history) are only kept for the last 3 rows of each sequence and before a prefix-cache checkpoint.
Needs VLLM_ML5_GDP_WY=1, _CONV_FUSE=1, _WY_CPREP=1, _WY_CUDA_RECUR=1.

VLLM_ML5_GDP_FUSE_WY=1 (default off): behind that projection, prep and recurrence run as one kernel
(csrc_gb10/wyp/wyf_kernels.cu), with no triangular factors in global memory.

VLLM_ML5_GDP_FUSE_NORM=1 (default off): that kernel also does the gated output norm and writes the output projection's
MXFP8 input. Needs VLLM_ML5_GATED_HQ=1.

VLLM_ML5_UP_W2_FUSE=1 (default off): the latent up-projection and the shared experts' w2 run as one GEMM over both inputs
side by side (K = latent + intermediate), so their sum is accumulated in FP32 and the residual write reads one update
instead of two. The latent RMSNorm writes the GEMM's MXFP8 input. Needs VLLM_ML5_RELU2_MX8=1 and VLLM_ML5_WIDE_DEFER=1.

VLLM_ML5_DECAY_BETA_FP4=1 (default off): the GDP decay / beta projection reads the NVFP4 rows the input projection reads,
with its weight as a sum of two NVFP4 terms. VLLM_ML5_ROUTER_MX8=1 (default off): the router and the latent
down-projection run as one GEMM on the latter's MXFP8 rows, with an MXFP8 router weight and FP32 logits. Each was the only reader of a BF16 copy of the normed
rows, which prefill then no longer writes.

VLLM_ML5_WIDE_S8=1 (default off, wide_hq.py): the residual streams stay in INT8 between the blocks, the GDP output
projection and the MoE output GEMM write INT8 updates, and the pass that stores the streams also leaves their share of the
next block's second read, so that the pass after the mixer reads one row of 3,072 values instead of three.

VLLM_ML5_W1_FUSE=1 (default off): the w1 GEMM of the shared experts / dense FFN applies the clamped ReLU^2 and writes
w2's MXFP8 input (same bits as VLLM_ML5_RELU2_MX8, which must be on).
"""

import ctypes
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

GDP_IN = os.environ.get("VLLM_ML5_GDP_FUSE_IN", "0") == "1"
GDP_WY = os.environ.get("VLLM_ML5_GDP_FUSE_WY", "0") == "1"
GDP_NORM = os.environ.get("VLLM_ML5_GDP_FUSE_NORM", "0") == "1"
W1 = os.environ.get("VLLM_ML5_W1_FUSE", "0") == "1"
UP_W2 = os.environ.get("VLLM_ML5_UP_W2_FUSE", "0") == "1"
DECAY_BETA = os.environ.get("VLLM_ML5_DECAY_BETA_FP4", "0") == "1"
ROUTER = os.environ.get("VLLM_ML5_ROUTER_MX8", "0") == "1"
S8 = os.environ.get("VLLM_ML5_WIDE_S8", "0") == "1"  # wide_hq.py
SMQA_UNION = os.environ.get("VLLM_ML5_SMQA_UNION", "0") == "1"  # sparse_mqa_union.py
MIN_TOKENS = int(os.environ.get("VLLM_ML5_TRUNK_MX8_MIN_TOKENS", "1024"))  # of all prefill twins, see set_min_tokens
_NORM_EPS = 1e-6
_LIB = None


def set_min_tokens(compilation_config) -> None:
    """With one of the flags on, start all prefill twins above the widest CUDA graph of the engine. One bound for all of
    them, so that who writes pre-quantized rows or INT8 streams and who reads them go on making the same choice."""
    global MIN_TOKENS
    if not (GDP_IN or W1 or UP_W2 or DECAY_BETA or ROUTER or S8 or SMQA_UNION):
        return
    widest = compilation_config.max_cudagraph_capture_size or 0
    MIN_TOKENS = max(MIN_TOKENS, widest + 1)
    logger.info("Fused trunk passes from %d tokens on (widest CUDA graph: %d)", MIN_TOKENS, widest)


def _lib():
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"a fused trunk pass got into a CUDA graph; they start at {MIN_TOKENS} tokens (set_min_tokens)")
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "tpf", "_tpf_C.so"))
        vp, i, f, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_longlong
        gemm = [i, vp, vp, vp, i, vp, f, i, i]  # fp4, a, a scales, weight tiles, k bytes, row / global scale, M, N
        lib.tpf_gemm_plain.argtypes = [*gemm, vp, vp, vp, i, vp, ll, i, vp]
        lib.tpf_gemm_split.argtypes = [vp, vp, vp, i, i, i, i, vp, vp, vp]
        lib.tpf_gemm_relu2.argtypes = [*gemm, vp, vp, f, vp]
        lib.tpf_gemm_gdp.argtypes = [
            *gemm, vp, ll, i, i, vp, ll, vp, ll, ll, ll, vp, vp, vp, i, vp, vp, vp, f, vp]
        lib.tpf_wide.argtypes = [ctypes.POINTER(_WidePrm), i, i, i, i, vp]
        lib.tpf_conv_state.argtypes = [vp, vp, ll, ll, ll, vp, vp, vp, i, i, vp]
        _LIB = lib
    return _LIB


def _check(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed: {rc}")


def _stream(x: torch.Tensor) -> int:
    return torch.cuda.current_stream(x.device).cuda_stream


class TileTwin:
    """A prefill twin (trunk_mx8.py) for the tpf GEMMs, stored as [N / 128][k bytes / 64]{[128 rows][64 k bytes],
    [128 rows][their 8 (NVFP4) or 2 bytes of scales]}, the 16-byte chunks c of row r at c ^ (r / 2 % 4) (tpf_gemm.cuh).

    Made from MXFP8 rows (e4m3 [N, K], E8M0 [N, K / 32]) or, with a global scale, NVFP4 rows (e2m1 [N, K / 2],
    e4m3 [N, K / 16])."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor | None = None) -> None:
        self.output_size, self.k_bytes = weight.shape
        self.fp4 = global_scale is not None
        parts = []
        for t in (weight, scale):
            t = F.pad(t.view(torch.uint8), (0, 0, 0, -self.output_size % 128))
            parts.append(t.view(t.shape[0] // 128, 128, self.k_bytes // 64, -1).transpose(1, 2))
        rows = torch.arange(128, device=weight.device)[:, None]
        chunks = torch.arange(4, device=weight.device) ^ (rows // 2 % 4)
        parts[0] = parts[0].unflatten(-1, (4, 16))[:, :, rows, chunks]
        self.tiles = torch.cat([t.flatten(2) for t in parts], -1).flatten(1)
        self.inv_global_scale = 1.0 / float(global_scale) if self.fp4 else 1.0

    @classmethod
    def from_humming(cls, layer) -> "TileTwin":
        """The weights of an MXFP8 Humming linear, which stores [K / 16][N][16 bytes] and, per 64 k and pair of rows
        (r, r + 8), a word with the two scales of each."""
        n, k = layer.output_size, layer.input_size
        weight = layer.weight.data.view(torch.uint8).view(k // 16, n, 16).transpose(0, 1).reshape(n, k)
        scale = layer.weight_scale.data.view(torch.uint8).view(k // 64, n // 16, 8, 2, 2)
        return cls(weight, scale.permute(1, 3, 2, 0, 4).reshape(n, k // 32))

    def args(self, rows: int, xq: torch.Tensor, xs: torch.Tensor, xts: torch.Tensor | None) -> tuple:
        """The kernels' leading arguments; the input is in Humming's process_input layout, as run_q takes it."""
        return (
            int(self.fp4), xq.data_ptr(), xs.data_ptr(), self.tiles.data_ptr(), self.k_bytes,
            xts.data_ptr() if self.fp4 else None, self.inv_global_scale, rows, self.output_size)

    def run_q(self, xq: torch.Tensor, xs: torch.Tensor, xts: torch.Tensor | None = None) -> torch.Tensor:
        return _gemm(self, xq, xs, xts)

    def run(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        raise RuntimeError("the fused trunk GEMMs need pre-quantized inputs (VLLM_ML5_WIDE_HQ=1, VLLM_ML5_RELU2_MX8=1)")


def wants_tiles(target: str, prefix: str) -> bool:
    """Whether trunk_mx8's twin for this linear goes to a GEMM of this module."""
    if target == "gdp_in":
        return GDP_IN
    if target == "gdp_out":
        from vllm.models.mistral.mistral_large5.nvidia import gated_hq

        return S8 and gated_hq.GATED_HQ
    if prefix.endswith(".w1"):
        return W1
    return UP_W2 and target == "shared"


def write_s8_update(linear) -> bool:
    """Have this linear, if it has a TileTwin, write its output as an INT8 update for wide_pass from MIN_TOKENS rows on."""
    if not getattr(linear.quant_method, "_tiles", False):
        return False
    linear._ml5_prefill_gemm = lambda twin, q, s, ts: _gemm(twin, q, s, ts, s8=True)
    return True


def _gemm(
    a: TileTwin, qa, sa, tsa=None, b: TileTwin | None = None, qb=None, sb=None, dtype=torch.bfloat16, s8: bool = False
) -> torch.Tensor:
    """a(qa), or a(qa) + b(qb) summed in FP32 for two twins of one format, output size and global scale; BF16 or FP32,
    or with s8 an INT8 update for wide_pass (values and BF16 scales in the first part of the BF16 rows)."""
    out = torch.empty((qa.shape[0], a.output_size), dtype=dtype, device=qa.device)
    second = (None, None, None, 0) if b is None else (qb.data_ptr(), sb.data_ptr(), b.tiles.data_ptr(), b.k_bytes)
    rc = _lib().tpf_gemm_plain(*a.args(qa.shape[0], qa, sa, tsa), *second, out.data_ptr(), a.output_size,
                               2 if s8 else int(dtype == torch.float32), _stream(qa))
    _check(rc, "tpf_gemm_plain")
    return out


# ---- wide-residual pass (the structs of tpf_wide.cuh)


def _struct(name: str, **fields) -> type:
    return type(name, (ctypes.Structure,), {"_fields_": list(fields.items())})


_P, _I, _F, _L = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_longlong
_WideRead = _struct("_WideRead", weight=_P, normed=_P, ld=_L, q=_P, qs=_P, ts=_P, eps=_F, mode=_I, store_normed=_I)
_WideUpdate = _struct("_WideUpdate", x=_P, bytes=_L, s8=_I)
_WideWrite = _struct("_WideWrite", wl=_P, rl=_P, forget=_F)
_WidePrm = _struct(
    "_WidePrm", st=_P, st_bytes=_L, u0=_WideUpdate, u=_WideUpdate, ux=_WideUpdate, out=_P, w0=_WideWrite, w=_WideWrite,
    read_logit=_P * 2, r=_WideRead * 2, next_rl=_P, next_logit=_P, next_forget=_F, rows=_I)


def _ptr(x: torch.Tensor | None) -> int | None:
    return None if x is None or not x.numel() else x.data_ptr()


def _wide_update(x: torch.Tensor | None, s8: bool = False) -> _WideUpdate:
    """None or a row stride of 0: no update."""
    if x is None or not x.stride(0):
        return _WideUpdate()
    return _WideUpdate(x.data_ptr(), x.stride(0) * x.element_size(), int(s8))


def _wide_write(connection) -> _WideWrite:
    if connection is None:
        return _WideWrite()
    write_logit, retention_logit, forget = connection
    return _WideWrite(write_logit.data_ptr(), retention_logit.data_ptr(), forget)


def wide_pass(
    streams, new_streams, write: int, connection, update, extra, deferred, reads, s8_in, s8_out, *,
    premix_in=False, premix=None, s8_updates=(False, False),
) -> None:
    """wide_hq's kernel for a call with a write (`write`: its WRITE); fills new_streams and the reads' outputs.

    premix (the next pass's retention logits, forget and read logits; needs s8_out): also leave the streams' share of that
    pass's read; premix_in: take it instead of the streams (write 2). s8_updates: update, deferred update are INT8."""
    prm = _WidePrm(st=streams.data_ptr(), st_bytes=streams.stride(0) * streams.element_size(),
                   u=_wide_update(update, s8_updates[0]), ux=_wide_update(extra), out=_ptr(new_streams),
                   w=_wide_write(connection), rows=streams.shape[0])
    if deferred is not None:
        prm.w0, prm.u0 = _wide_write(deferred[:3]), _wide_update(deferred[3], s8_updates[1])
    if premix is not None:
        prm.next_rl, prm.next_forget, prm.next_logit = premix[0].data_ptr(), premix[1], premix[2].data_ptr()
    for i, r in enumerate(reads):
        if r is None:
            continue
        logit, weight, out, q, s, ts, eps, mode, store = r
        prm.read_logit[i] = logit.data_ptr()
        prm.r[i] = _WideRead(weight.data_ptr(), _ptr(out), out.stride(0) if out.numel() else 0, _ptr(q), _ptr(s), _ptr(ts),
                             eps, mode, int(store))
    rc = _lib().tpf_wide(ctypes.byref(prm), write, int(reads[1] is not None), 2 if premix_in else int(s8_in), int(s8_out),
                         _stream(streams))
    _check(rc, "tpf_wide")


# ---- w1 + clamped ReLU^2 -> w2


def w1_relu2(twin, xq, xs, xts, clamp_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """w1's GEMM, then mlp.clamped_relu2_mx8 of its BF16 result: e4m3 [M, N], E8M0 per 32 as int32 [M, N / 128]."""
    rows, n = xq.shape[0], twin.output_size
    q = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=xq.device)
    s = torch.empty((rows, n // 128), dtype=torch.int32, device=xq.device)
    rc = _lib().tpf_gemm_relu2(
        *twin.args(rows, xq, xs, xts), q.data_ptr(), s.data_ptr(), clamp_scale, _stream(xq))
    _check(rc, "tpf_gemm_relu2")
    return q, s


def _w2_input(x, q, s, ts, clamp_scale: float, key1: int) -> tuple[torch.Tensor, torch.Tensor]:
    """w2's MXFP8 input from w1's pre-quantized one, for calls the prefill twins take."""
    from vllm.models.mistral.mistral_large5.nvidia import mlp, trunk_mx8

    if W1:
        return w1_relu2(trunk_mx8._REGISTRY[key1][0]._mx8, q, s, ts, clamp_scale)
    y = trunk_mx8._trunk_hq_linear_impl(x, q, s, ts, None, key1, 0)
    return mlp.clamped_relu2_mx8(y, clamp_scale)


def _w1_w2_impl(
    x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, ts: torch.Tensor,
    clamp_scale: float, key1: int, key2: int, n: int,
) -> torch.Tensor:
    from vllm.models.mistral.mistral_large5.nvidia import mlp, trunk_mx8

    if x.shape[0] < MIN_TOKENS:
        y = trunk_mx8._trunk_hq_linear_impl(x, q, s, ts, None, key1, 0)
        return mlp._relu2_w2_impl(y, clamp_scale, key2, n)
    return trunk_mx8._REGISTRY[key2][0]._mx8.run_q(*_w2_input(x, q, s, ts, clamp_scale, key1))


def _w1_w2_fake(x, q, s, ts, clamp_scale, key1, key2, n):
    return x.new_empty((x.shape[0], n))


direct_register_custom_op(op_name="ml5_w1_relu2_w2", op_func=_w1_w2_impl, fake_impl=_w1_w2_fake)


def _w1_key(w1, x) -> int:
    """w1's twin if it takes the pre-quantized input x, else -1."""
    return getattr(w1.quant_method, "_mx8_key", -1) if getattr(x, "hq_mode", 0) and w1.bias is None else -1


def w1_w2(w1, x, clamp_scale: float, key2: int, n: int) -> torch.Tensor | None:
    """w2(relu2(w1(x))) in one op, or None when w1 has no twin that takes the pre-quantized input x."""
    if not W1 or (key1 := _w1_key(w1, x)) < 0:
        return None
    return torch.ops.vllm.ml5_w1_relu2_w2(x.normed, x.data, x.scale, x.ts, clamp_scale, key1, key2, n)


# ---- latent up-projection + shared w2

_MOES: list = []
_UP_TILES: dict[int, TileTwin] = {}  # the up-projections' weights, by _MOES index


def register_moe(moe) -> int:
    """The key `moe_outputs` passes to its op for this MistralLatentMoE."""
    _MOES.append(moe)
    return len(_MOES) - 1


def _moe_outputs_impl(
    routed: torch.Tensor, x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, ts: torch.Tensor,
    key: int, key1: int, key2: int, s8: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8, wide_hq

    moe = _MOES[key]
    shared, up = moe.shared_experts, moe.routed_expert_up_proj
    rows, n = x.shape[0], moe.hidden_size
    if rows < MIN_TOKENS:
        return (
            up(moe.routed_expert_norm(routed))[0],
            _w1_w2_impl(x, q, s, ts, shared.clamp_scale, key1, key2, n),
        )
    q2, s2 = _w2_input(x, q, s, ts, shared.clamp_scale, key1)
    norm = moe.routed_expert_norm
    q1, s1 = wide_hq.norm_mx8(routed, norm.weight, norm.variance_epsilon)
    if (up_tiles := _UP_TILES.get(key)) is None:
        up_tiles = _UP_TILES[key] = TileTwin.from_humming(up)
    out = _gemm(up_tiles, q1, s1, None, trunk_mx8._REGISTRY[key2][0]._mx8, q2, s2, s8=s8)
    return out, out.new_zeros((1, n)).expand(rows, n)


def _moe_outputs_fake(routed, x, q, s, ts, key, key1, key2, s8):
    n = _MOES[key].hidden_size
    return x.new_empty((x.shape[0], n)), x.new_empty((x.shape[0], n))


direct_register_custom_op(op_name="ml5_moe_outputs", op_func=_moe_outputs_impl, fake_impl=_moe_outputs_fake)


def fuses_outputs(moe) -> bool:
    """Whether the up-projection and the shared w2 of this MistralLatentMoE have the twins for moe_outputs."""
    from vllm.models.mistral.mistral_large5.nvidia import mlp, wide_hq

    shared = moe.shared_experts
    return (
        UP_W2 and mlp.RELU2_MX8 and wide_hq.DEFER and shared.w2.tp_size == 1 and shared.w1.bias is None
        and getattr(shared.w1, "_ml5_hq", (0, 0))[0] != 0 and mlp._w2_mx8_key(shared.w2) >= 0
        and getattr(moe.routed_expert_up_proj, "_ml5_hq", (0, 0))[0] == 2)


def moe_outputs(moe, routed, x) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The two residual updates of a latent MoE (up_proj(norm(routed)), shared(x)), or None if not fuses_outputs(moe).

    From MIN_TOKENS rows on, the first is their sum (moe.s8_update: as an INT8 update) and the second is zero with a row
    stride of 0.
    """
    from vllm.models.mistral.mistral_large5.nvidia import mlp

    shared = moe.shared_experts
    if not fuses_outputs(moe) or (key1 := _w1_key(shared.w1, x)) < 0:
        return None
    return torch.ops.vllm.ml5_moe_outputs(
        routed, x.normed, x.data, x.scale, x.ts, moe.fused_key, key1, mlp._w2_mx8_key(shared.w2), moe.s8_update)


# ---- router and decay / beta projection on the quantized rows

_ROUTER_TILES: dict[int, torch.Tensor] = {}  # the down-projections' weight tiles, then the gates', by _MOES index
_GDPS: list = []
_DECAY_BETA_TILES: dict[int, tuple[TileTwin, TileTwin]] = {}


def takes_router(moe) -> bool:
    """Whether the router of this MistralLatentMoE reads the down-projection's input (router_and_latent)."""
    return ROUTER and getattr(moe.routed_expert_down_proj, "_ml5_hq", (0, 0))[0] == 2


def split_gemm(tiles: torch.Tensor, q: torch.Tensor, s: torch.Tensor, n0: int, n1: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The BF16 output of the first n0 columns' MXFP8 weight tiles and the FP32 output of the n1 columns after them."""
    rows, k = q.shape
    out0 = torch.empty((rows, n0), dtype=torch.bfloat16, device=q.device)
    out1 = torch.empty((rows, n1), dtype=torch.float32, device=q.device)
    rc = _lib().tpf_gemm_split(
        q.data_ptr(), s.data_ptr(), tiles.data_ptr(), k, rows, n0 + n1, n0, out0.data_ptr(), out1.data_ptr(), _stream(q))
    _check(rc, "tpf_gemm_split")
    return out0, out1


def _router_impl(
    x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, key: int, experts: int, latent: int
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8, wide_hq

    gate, down = _MOES[key].gate, _MOES[key].routed_expert_down_proj
    if x.shape[0] < MIN_TOKENS:
        quantized = wide_hq.HummingQAct(q, s, x.dtype, x.shape, wide_hq.kMxfp8Dynamic, normed=x, hq_mode=2)
        return gate(x)[0], down(quantized)[0]
    if (tiles := _ROUTER_TILES.get(key)) is None:
        router = TileTwin(*trunk_mx8.quantize_mxfp8_rows(gate.weight.data.bfloat16(), x.device))
        tiles = _ROUTER_TILES[key] = torch.cat([TileTwin.from_humming(down).tiles, router.tiles])
    routed_input, logits = split_gemm(tiles, q, s, latent, experts)
    return logits, routed_input


def _router_fake(x, q, s, key, experts, latent):
    return x.new_empty((x.shape[0], experts), dtype=torch.float32), x.new_empty((x.shape[0], latent))


direct_register_custom_op(op_name="ml5_router_mx8", op_func=_router_impl, fake_impl=_router_fake)


def router_and_latent(moe, x) -> tuple[torch.Tensor, torch.Tensor]:
    """The FP32 logits of moe.gate and the down-projection's output from the latter's quantized input."""
    return torch.ops.vllm.ml5_router_mx8(
        x.normed, x.data, x.scale, moe.fused_key, moe.gate.weight.shape[0], moe.routed_expert_down_proj.output_size)


def register_gdp(gdp) -> int:
    """The key `decay_beta` passes to its op for this MistralGDPAttention."""
    _GDPS.append(gdp)
    return len(_GDPS) - 1


def takes_decay_beta(gdp) -> bool:
    """Whether the decay / beta projection of this layer reads wqkv_gate's NVFP4 input (decay_beta)."""
    return (
        DECAY_BETA
        and getattr(gdp.wqkv_gate, "_ml5_hq", (0, 0))[0] == 3
        and getattr(getattr(gdp.w_decay_beta, "weight", None), "dtype", None) == torch.bfloat16
    )


def _decay_beta_impl(
    x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, ts: torch.Tensor, key: int, n: int
) -> torch.Tensor:
    gdp = _GDPS[key]
    if x.shape[0] < MIN_TOKENS:
        return gdp._decay_beta(x)
    if (terms := _DECAY_BETA_TILES.get(key)) is None:
        terms = _DECAY_BETA_TILES[key] = two_terms(gdp.w_decay_beta.weight.data)
    return _gemm(terms[0], q, s, ts, terms[1], q, s)


def two_terms(weight: torch.Tensor) -> tuple[TileTwin, TileTwin]:
    """NVFP4 twins with one global scale whose sum is close to the BF16 weight."""
    from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8

    packed, scale, gs = trunk_mx8.quantize_nvfp4_rows(weight, weight.device)
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(-2).long()
    lut = torch.tensor(trunk_mx8._E2M1, device=weight.device)
    first = torch.cat([lut, -lut])[codes] * scale.float().repeat_interleave(16, -1) / gs
    rest = trunk_mx8.quantize_nvfp4_rows((weight.float() - first).bfloat16(), weight.device, global_scale=gs)
    return TileTwin(packed, scale, gs), TileTwin(*rest)


def _decay_beta_fake(x, q, s, ts, key, n):
    return x.new_empty((x.shape[0], n))


direct_register_custom_op(op_name="ml5_gdp_decay_beta", op_func=_decay_beta_impl, fake_impl=_decay_beta_fake)


def decay_beta(gdp, x) -> torch.Tensor:
    """[tokens, heads * (1 + householder)] decay and beta logits from wqkv_gate's pre-quantized input."""
    return torch.ops.vllm.ml5_gdp_decay_beta(
        x.normed, x.data, x.scale, x.ts, gdp.fused_key, gdp.local_v_heads * (1 + gdp.num_householder))


# ---- GDP input projection


@dataclass(slots=True)
class FusedRows:
    """What the fused projection leaves for the attention op of the same layer call."""

    rows: torch.Tensor  # [T, N]: INT8 q / k and their FP32 scales, BF16 v and gate (tpf_gemm.cuh, EpiGdp)
    tail: torch.Tensor  # [sequences, 3, qkv]: the last raw rows (slot 3 - i: row end - i)
    ck_rows: torch.Tensor | None  # [3 * sequences, qkv]: the raw rows before each checkpoint
    ck_starts: torch.Tensor | None  # per sequence, the row of ck_rows its token 0 would have


_CK_CACHE = None


def _checkpoint_windows(checkpoint, num_prefills: int, num_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per prefill sequence (with zero-length padding rows) its checkpoint offset (0: none) and FusedRows.ck_starts."""
    global _CK_CACHE
    if _CK_CACHE is None or _CK_CACHE[0] is not checkpoint:
        offsets = [o or 0 for o in checkpoint.offsets[-num_prefills:]]
        offsets += [0] * (num_rows - num_prefills)
        starts = [3 * i + 3 - o for i, o in enumerate(offsets)]
        host = torch.tensor([offsets, starts], dtype=torch.int32)
        dev = host.to(checkpoint.checkpoint_offsets.device, non_blocking=True)
        _CK_CACHE = (checkpoint, dev[0], dev[1])
    return _CK_CACHE[1], _CK_CACHE[2]


def _gdp_applies(gdp, metadata, rows: int) -> bool:
    from vllm.models.mistral.mistral_large5.nvidia import gdp_wy_prefill as wy

    if (
        metadata is None
        or not metadata.num_prefills
        or metadata.num_decode_tokens
        or metadata.num_spec_decodes
        or metadata.num_prefill_tokens != metadata.num_actual_tokens
        or metadata.num_actual_tokens < max(wy.MIN_TOKENS, 1)
        or metadata.num_actual_tokens > rows
        or metadata.prefill_state_indices is None
        or metadata.prefill_has_initial_state is None
        or metadata.prefill_query_start_loc is None
        or gdp.prefills_in_cudnn
        or not (wy.ENABLED and wy.CONV_FUSE and wy.CPREP and wy._CUDA_RECUR)
    ):
        return False
    conv_state, conv_weight = gdp._conv_state_and_weight()
    ssm_state = gdp.kv_cache[1]
    return (
        (gdp.head_k_dim, gdp.head_v_dim, gdp.num_householder, gdp.tp_size) == (128, 64, 3, 1)
        and conv_weight.numel() == 4 * conv_weight.shape[0]
        and conv_weight.dtype == conv_state.dtype == torch.bfloat16
        and conv_state.shape[2] >= 3
        and (gdp._checkpoint_exporter.state_len or conv_state.shape[2]) == 3
        and ssm_state.dtype == torch.float32
        and ssm_state.stride(3) == 1
        and ssm_state.stride(2) == 128
        and metadata.prefill_state_indices.dtype == torch.int32
        and metadata.prefill_state_indices.is_contiguous()
        and metadata.prefill_query_start_loc.dtype == torch.int32
    )


def gdp_input(gdp, twin, xq, xs, xts) -> torch.Tensor | None:
    """wqkv_gate's prefill GEMM (trunk_mx8 calls it in place of the twin); None: not this batch."""
    metadata = gdp._metadata()
    if not _gdp_applies(gdp, metadata, xq.shape[0]):
        return None
    rows = metadata.num_actual_tokens
    cu = metadata.prefill_query_start_loc
    n_seq = cu.shape[0] - 1
    conv_state, conv_weight = gdp._conv_state_and_weight()
    weight = conv_weight.reshape(conv_weight.shape[0], -1)
    has = metadata.prefill_has_initial_state
    if has.dtype == torch.bool:
        has = has.view(torch.uint8)
    nqk, nqkv = gdp.q_dim + gdp.k_dim, gdp.q_dim + gdp.k_dim + gdp.v_dim
    out = torch.empty((xq.shape[0], twin.output_size), dtype=torch.bfloat16, device=xq.device)
    tail = out.new_empty((n_seq, 3, nqkv))
    offsets = starts = ck_rows = None
    if metadata.checkpoint is not None and gdp._exports_checkpoints:
        offsets, starts = _checkpoint_windows(metadata.checkpoint, metadata.num_prefills, n_seq)
        ck_rows = out.new_empty((3 * n_seq, nqkv))
    rc = _lib().tpf_gemm_gdp(
        *twin.args(rows, xq, xs, xts), out.data_ptr(), out.stride(0), nqk, nqkv,
        weight.data_ptr(), weight.stride(0), conv_state.data_ptr(), *conv_state.stride(),
        metadata.prefill_state_indices.data_ptr(), has.data_ptr(), cu.data_ptr(), n_seq,
        None if offsets is None else offsets.data_ptr(), tail.data_ptr(),
        None if ck_rows is None else ck_rows.data_ptr(), _NORM_EPS, _stream(xq))
    _check(rc, "tpf_gemm_gdp")
    gdp._fused_rows = FusedRows(out, tail, ck_rows, starts)
    if not _LOGGED:
        _LOGGED.append(1)
        logger.info("VLLM_ML5_GDP_FUSE_IN: conv + norms in the GDP input GEMM (%d rows)", rows)
    return out


_LOGGED: list = []
_LIBWYF = None


def _libwyf():
    global _LIBWYF
    if _LIBWYF is None:
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "wyp", "_wyf_C.so"))
        vp, i, f, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_longlong
        lib.wyf_launch.argtypes = [
            vp, ll, ll, vp, ll, vp, ll, i, vp, ll, i, vp, vp, f, i, f, vp, ll, vp, vp, f, vp, vp,
            vp, ll, ll, vp, vp, vp, i, vp, vp, ll, ll, vp, i, i, vp]
        _LIBWYF = lib
    return _LIBWYF


_CLAIMS: torch.Tensor | None = None
_LAUNCHES = 0


def _claims(x: torch.Tensor, n_seq: int) -> tuple[int, int]:
    """wyf's prefetch claims (an int per 8 tokens, shared by all launches) and the number of this launch."""
    global _CLAIMS, _LAUNCHES
    need = x.shape[0] // 8 + n_seq + 1
    if _CLAIMS is None or _CLAIMS.numel() < need:
        _CLAIMS = torch.zeros(need, dtype=torch.int32, device=x.device)
    _LAUNCHES += 1
    return _CLAIMS.data_ptr(), _LAUNCHES


_NORMED: tuple[int, torch.Tensor, torch.Tensor] | None = None


def take_normed(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The MXFP8 rows and scales that `gdp_prefill` made in place of its output x, once."""
    global _NORMED
    normed, _NORMED = _NORMED, None
    if normed is None:
        return None
    assert normed[0] == x.data_ptr()
    return normed[1:]


def gdp_prefill(gdp, metadata, fused: FusedRows, decay, beta_logits, output) -> None:
    """The delta rule of a batch whose projections `gdp_input` made, then its conv states and checkpoints.

    With GDP_NORM, `output` stays unwritten and gated_hq gets the normed rows from `take_normed`."""
    global _NORMED
    from vllm.models.mistral.mistral_large5.nvidia import gated_hq
    from vllm.models.mistral.mistral_large5.nvidia import gdp as gdp_mod
    from vllm.models.mistral.mistral_large5.nvidia import gdp_wy_prefill as wy

    x, stream = fused.rows, _stream(fused.rows)
    heads, dim_k, n_house = gdp.local_v_heads, gdp.head_k_dim, gdp.num_householder
    nqk, nqkv = gdp.q_dim + gdp.k_dim, gdp.q_dim + gdp.k_dim + gdp.v_dim
    cu, slots = metadata.prefill_query_start_loc, metadata.prefill_state_indices
    has = metadata.prefill_has_initial_state
    if has.dtype == torch.bool:
        has = has.view(torch.uint8)
    n_seq = cu.shape[0] - 1
    conv_state, _ = gdp._conv_state_and_weight()
    ssm_state = gdp.kv_cache[1]

    checkpoint = metadata.checkpoint if gdp._exports_checkpoints else None
    if checkpoint is None:
        ck_states, ck = ssm_state, (wy._no_checkpoints(n_seq, x.device), ssm_state)
    else:
        chunks, row0, n_rows = gdp_mod._wy_checkpoint_chunks(checkpoint, metadata.num_prefills, n_seq, n_house)
        ck_states = ssm_state.new_empty(n_rows, *ssm_state.shape[1:])
        ck = (chunks, ck_states[row0:])
    a_log, dt_bias = gdp.A_log.float().contiguous(), gdp.dt_bias.float().contiguous()

    gates = (
        decay.data_ptr(), decay.stride(0), int(decay.dtype == torch.float32),
        beta_logits.data_ptr(), beta_logits.stride(0), int(beta_logits.dtype == torch.float32),
        a_log.data_ptr(), dt_bias.data_ptr(), gdp.decay_lower_bound or 0.0, int(gdp.decay_lower_bound is not None))
    seqs = (slots.data_ptr(), has.data_ptr(), cu.data_ptr(), n_seq)
    qk8 = (x.data_ptr(), 2 * x.stride(0), nqk)
    v = (x[:, nqk:].data_ptr(), x.stride(0))
    out = (output.data_ptr(), output.stride(0))
    states = (ssm_state.data_ptr(), ssm_state.stride(0), ssm_state.stride(1), *seqs,
              ck[0].data_ptr(), ck[1].data_ptr(), ck[1].stride(0), ck[1].stride(1))
    if GDP_WY:
        norm = (None, None, 0.0, None, None)
        if GDP_NORM and gated_hq.takes_mxfp8(gdp.o_norm, gdp.o_proj):
            q = x.new_empty((x.shape[0], gdp.output_dim), dtype=torch.float8_e4m3fn)
            s = x.new_empty((x.shape[0], gdp.output_dim // 32), dtype=torch.uint8)
            for t in (q, s):
                t[output.shape[0] :].zero_()
            norm = (x[:, nqkv:].data_ptr(), gdp.o_norm.weight.data_ptr(), gdp.o_norm.eps, q.data_ptr(), s.data_ptr())
            _NORMED = (output.data_ptr(), q, s)
        rc = _libwyf().wyf_launch(*qk8, *v, *gates, dim_k**-0.5, *out, *norm, *states, *_claims(x, n_seq), heads, stream)
        _check(rc, "wyf_launch")
    else:
        n_chunks = -(-output.shape[0] * n_house // wy._BT) + n_seq
        t_scr = x.new_empty((n_chunks, heads, wy._BT, wy._BT))
        m_scr = x.new_empty((n_chunks, heads, 32, wy._BT))
        no_conv = (None, None, None, 0, None, None, None, 0, 0, 0)  # filters, states: the projection used them
        rc = wy._libwyp().wyp_launch(
            None, None, None, 0, *no_conv, *seqs, *gates, _NORM_EPS, None, None, None, 0,
            t_scr.data_ptr(), m_scr.data_ptr(), heads, n_chunks, *qk8, stream)
        _check(rc, "wyp_launch")
        rc = wy._libwyr().wyr_launch(
            None, 0, None, 0, None, None, *v, *no_conv, *gates, dim_k**-0.5, _NORM_EPS,
            *out, t_scr.data_ptr(), m_scr.data_ptr(), *states, heads, 0, *qk8, stream)
        _check(rc, "wyr_launch")
    rc = _lib().tpf_conv_state(
        fused.tail.data_ptr(), conv_state.data_ptr(), *conv_state.stride(), *seqs, nqkv, stream)
    _check(rc, "tpf_conv_state")
    if checkpoint is not None:
        gdp._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=fused.ck_rows,
            conv_state=conv_state,
            cu_seqlens=fused.ck_starts,
            recurrent_checkpoint=ck_states,
            recurrent_state=ssm_state,
        )
