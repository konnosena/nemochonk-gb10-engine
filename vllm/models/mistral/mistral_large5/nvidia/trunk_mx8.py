# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Prefill-only MXFP8 W8A8 twins of the online-INT4 trunk linears (dev).

VLLM_ML5_TRUNK_MX8=1 (default off): for the GDP wqkv_gate / o_proj, the shared experts w1 / w2 and the
dense FFN w1 / w2, the INT4 W4A16 weights stay for decode, and an MXFP8 copy (e4m3 + one E8M0 scale per
32 input channels, scale 2^ceil(log2(amax / 448)) = the checkpoint's rule) is added. The copy runs on the
same Humming MXFP8 W8A8 GEMM as the attention / latent projections (activations quantized dynamically
per 32, MMA kind::mxf8f6f4) and is used when a call has >= trunk_fused.MIN_TOKENS rows
(VLLM_ML5_TRUNK_MX8_MIN_TOKENS, default 1024). CUDA graphs of that size may contain it: it reads nothing but its input.

Memory: one byte per weight + 1/32 byte of scale, i.e. ~2.85 GiB for this model (all four targets); vLLM
profiles after loading, so the KV-cache pool shrinks by that much. VLLM_ML5_TRUNK_MX8_TARGETS selects a
subset: gdp_in (1.69 GiB), gdp_out (0.14), shared (0.68), dense (0.28).

The twin is held by the per-layer quant-method object, not registered as a submodule, so the model
loader, layerwise reload and named_parameters never see it.

round 5: VLLM_ML5_TRUNK_FP4=gdp_in[,gdp_out,...] makes the twin of those targets NVFP4 W4A4
instead (e2m1 + one e4m3 scale per 16 input channels + a per-tensor FP32 scale; activations quantized
dynamically per 16 with a per-token FP32 scale, Humming kind::mxf4nvf4 GEMM, ~1.5x the MXFP8 twin's speed at
7040 rows). Group scales: VLLM_ML5_TRUNK_FP4_SCALE=mse (default; per group the e4m3 scale among amax/6 x
{1, .95, .9, .85, .8, .75} and the next e4m3 step up with the smallest squared error) or amax (amax/6); the
per-tensor scale then takes the Frobenius-optimal factor <W, Q> / <Q, Q>. Model layers with index <
VLLM_ML5_TRUNK_FP4_SKIP (default 0) keep the MXFP8 twin.
"""

import os
from types import SimpleNamespace

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op
from vllm.model_executor.layers.quantization.online.int4 import (
    Int4PerGroup16AsymLMHeadMethod,
    Int4PerGroup32AsymLMHeadMethod,
)
from vllm.models.mistral.mistral_large5.nvidia import trunk_fused

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_ML5_TRUNK_MX8", "0").lower() in ("1", "true")
WIDE_HQ = os.environ.get("VLLM_ML5_WIDE_HQ", "0") == "1"
TARGETS = frozenset(
    t.strip()
    for t in os.environ.get("VLLM_ML5_TRUNK_MX8_TARGETS", "gdp_in,gdp_out,shared,dense,attn,latent").split(",")
    if t.strip()
)
FP4_TARGETS = frozenset(
    t.strip() for t in os.environ.get("VLLM_ML5_TRUNK_FP4", "").split(",") if t.strip()
)
FP4_SKIP = int(os.environ.get("VLLM_ML5_TRUNK_FP4_SKIP", "0") or 0)
FP4_SCALE = os.environ.get("VLLM_ML5_TRUNK_FP4_SCALE", "mse").strip().lower()
# round 11: VLLM_ML5_MTP_TWIN=1 -> the MTP drafter's input projection (eagle_linear, INT4 for decode)
# also gets a twin (target "mtp_in"; NVFP4 if "mtp_in" is in VLLM_ML5_TRUNK_FP4)
MTP_TWIN = os.environ.get("VLLM_ML5_MTP_TWIN", "1") == "1"
if trunk_fused.MIN_TOKENS <= 128:
    raise ValueError("VLLM_ML5_TRUNK_MX8_MIN_TOKENS must be above 128: decode batches are for the INT4 weights")

_stats = {"layers": 0, "bytes": 0, "by_target": {}}

# round 8: VLLM_ML5_TRUNK_TUNE=1 -> Humming block configs measured on GB10 (bench/t_hcfg*.py) for
# calls with > TUNE_MIN_M rows; smaller calls keep Humming's heuristic table. Same kernels, other tilings: outputs are
# bit-identical except where the heuristic used stream-k (split-K order).
TUNE = os.environ.get("VLLM_ML5_TRUNK_TUNE", "0").lower() in ("1", "true")
# round 11: default 256 (was 4096). Humming's heuristic interval around 257..511 rows picks a 192x128 / 3-stage MXFP8
# tiling that runs 25-40x slower than these (3072x4096: 3.5 ms vs 0.08 ms at 383 rows; bench/t_hsmall.py), which made
# prompts and prefix-cache tails of ~260-500 tokens cost ~0.25 s more; the tuned tilings are as fast or faster from 256 up.
TUNE_MIN_M = int(os.environ.get("VLLM_ML5_TRUNK_TUNE_MIN_M", "256"))
_TA = {"block_shape": (128, 256), "warp_shape": (64, 64)}
_TB = {"block_shape": (128, 128), "warp_shape": (64, 32), "num_stages": 4}
_TUNED = {  # (fp4, N, K) -> overrides of the heuristic config for large M
    (True, 18432, 3072): dict(_TB, raster_group_m=32),     # gdp_in (NVFP4)
    (True, 4096, 3072): dict(_TB, use_stream_k=False),     # shared w1 (NVFP4)
    (False, 3072, 4096): dict(_TB, raster_group_m=4),      # shared w2
    (False, 3072, 1536): dict(_TB, raster_group_m=4, use_tma_b=False, use_tma_bs=False),  # gdp_out (round 9: B by cp.async, -10% at 9856 rows)
    (False, 12288, 3072): dict(_TA),                       # dense w1
    (False, 3072, 12288): dict(_TA, raster_group_m=8),     # dense w2
    (False, 768, 3072): dict(_TA, use_stream_k=False),     # routed_expert_down_proj
    (False, 3072, 768): dict(_TB, raster_group_m=4),       # routed_expert_up_proj
    (False, 4608, 3072): dict(_TB, use_stream_k=False),    # SparseMQA qkv_proj (native MXFP8; round 11)
}


# round 11: VLLM_ML5_TRUNK_TUNE_SMALL=1 (default) -> below TUNE_MIN_M two of the heuristic's MXFP8 tilings are replaced:
# 192x128 / 96x32 warps / 3 stages (161..192 rows) and 64x128 / 32x32 / 5 stages (49..64 rows) ran 8-40x slower on GB10
# (bench/t_hsmall.py, results/t_hsmall2.txt: 4608x3072 at 176 rows 1.76 ms vs 0.12 ms, 3072x4096 at 64 rows 0.39 vs
# 0.05 ms, 3072x768 at 49 rows 0.30 vs 0.05 ms); those intervals take 128x128 / 64x32 / 4 stages without stream-k.
TUNE_SMALL = os.environ.get("VLLM_ML5_TRUNK_TUNE_SMALL", "1") == "1"


def _fix_small(c: dict) -> dict:
    bs, ws = c.get("block_shape"), c.get("warp_shape")
    if not TUNE_SMALL or bs is None or ws is None:
        return c
    if not ((bs[0] == 192 and ws[0] == 96) or (bs[0] == 64 and bs[1] == 128 and c.get("num_stages") == 5)):
        return c
    c = dict(c)
    c["block_shape"] = [128, 128, bs[2]]
    c["warp_shape"] = [64, 32, ws[2]]
    c["num_stages"] = 4
    c["use_stream_k"] = False
    return c


# round 12: VLLM_ML5_DEC_TUNE=1 (default) -> decode-row Humming tilings measured on GB10 with cold weights
# (bench/t_dec_tune2.py: the timed graph cycles through >= 100 MB of distinct layers) override the heuristic's for
# these GEMMs. Key (kind, N, K): kind "i4" (INT4 g32 asym trunk) or "mx8"; value: [(lo, hi, overrides)] for rows
# (lo, hi]. Same kernels, other tilings.
DEC_TUNE = os.environ.get("VLLM_ML5_DEC_TUNE", "1") == "1"
_B8 = {"block_shape": (8, 128, 64), "warp_shape": (8, 32, 64)}   # bk*2 of the heuristic 8x128x32 tile
_M16 = {"block_shape": (16, 128, 128), "warp_shape": (16, 32, 128)}
_DEC_TUNED: dict = {  # results/t_dec_tune2.txt (us: heuristic -> tuned, bound)
    # gdp_in M=16 152.0 -> 144.5 (139.3); the M=32 tile (16x256x128, 150.7 -> 147.1 cold) was 4 us slower than the
    # heuristic in serving at c32 (prof r12hp vs r12dp), so M 17..32 keeps the heuristic
    ("i4", 18432, 3072): [(8, 16, {"block_shape": (16, 128, 128)})],
    ("i4", 4096, 3072): [(1, 8, _B8)],                                       # shared w1 M=3 33.5 -> 31.9 (31.0)
    ("i4", 3072, 4096): [(1, 8, _B8)],                                       # shared w2 M=3 39.2 -> 32.9 (31.0)
    ("i4", 3072, 1536): [(1, 8, {"num_stages": 7}), (8, 16, {"num_stages": 5}),  # gdp_out M=3 14.2 -> 13.8, 16: -> 13.2
                         (16, 32, _M16)],                                    # M=32 13.9 -> 13.2 (11.6)
    ("i4", 3072, 12288): [(1, 8, {"num_stages": 6})],                        # dense w2 M=3 98.9 -> 94.3 (92.9)
    ("mx8", 768, 3072): [(1, 32, {"use_stream_k": False})],                  # latent down 14.3-14.9 -> 13.3-14.0 (10.4)
}


def _resolve_table(layer_config, compute_config) -> list | None:
    from humming.kernel.humming import HummingKernel

    lc = layer_config.to_str() if hasattr(layer_config, "to_str") else layer_config
    _, _, table = HummingKernel._resolve_configs(lc, compute_config, None, torch.cuda.current_device())
    return [list(e) for e in table] if isinstance(table, list) and table else None


def _apply_ranges(table: list, ranges: list) -> list:
    """Split the heuristic intervals at the tuned boundaries; tuned rows take the heuristic config + overrides."""
    out = []
    for lo, hi, c in table:
        cuts = sorted({lo, hi, *[b for r in ranges for b in r[:2] if lo < b < hi]})
        for a, b in zip(cuts, cuts[1:]):
            cc = c
            for rlo, rhi, ov in ranges:
                if rlo <= a and b <= rhi:
                    cc = dict(c)
                    for key, val in ov.items():
                        cc[key] = list(val) if isinstance(val, tuple) else val
            out.append([a, b, cc])
    return out


def dec_tuning(layer_config, compute_config, kind: str, n: int, k: int, base: str | None = None) -> str | None:
    """`base` (a tuning JSON or None for the heuristic table) with the decode-row overrides of (kind, n, k)."""
    ranges = _DEC_TUNED.get((kind, n, k)) if DEC_TUNE else None
    if not ranges:
        return base
    import json

    table = json.loads(base) if base else _resolve_table(layer_config, compute_config)
    if not table:
        return base
    logger.info_once("VLLM_ML5_DEC_TUNE: decode-row Humming tilings for %d GEMM shapes", len(_DEC_TUNED))
    return json.dumps(_apply_ranges(table, ranges))


def humming_tuning(layer_config, compute_config, fp4: bool, n: int, k: int) -> str | None:
    return dec_tuning(layer_config, compute_config, "mx8", n, k, _humming_tuning(layer_config, compute_config, fp4, n, k)) \
        if not fp4 else _humming_tuning(layer_config, compute_config, fp4, n, k)


def _humming_tuning(layer_config, compute_config, fp4: bool, n: int, k: int) -> str | None:
    """Humming tuning table (JSON) for this GEMM: the heuristic intervals up to TUNE_MIN_M rows, then the tuned
    config; None when off or not a tuned shape."""
    if not TUNE or (fp4, n, k) not in _TUNED:
        return None
    import json

    from humming.kernel.humming import HummingKernel

    lc = layer_config.to_str() if hasattr(layer_config, "to_str") else layer_config
    _, _, table = HummingKernel._resolve_configs(lc, compute_config, None, torch.cuda.current_device())
    if not isinstance(table, list) or not table:
        return None
    out = []
    for lo, hi, c in table:
        if lo >= TUNE_MIN_M:
            break
        out.append([lo, min(hi, TUNE_MIN_M), c if fp4 else _fix_small(c)])
    big = dict(table[-1][2])
    for key, val in _TUNED[(fp4, n, k)].items():
        big[key] = [val[0], val[1], big[key][2]] if isinstance(val, tuple) else val
    out.append([TUNE_MIN_M, 1 << 30, big])
    logger.info_once("VLLM_ML5_TRUNK_TUNE: tuned Humming configs above %d rows", TUNE_MIN_M)
    return json.dumps(out)


def target_of(prefix: str, layer=None) -> str | None:
    """Which twin group a trunk linear belongs to, or None (not a target)."""
    if MTP_TWIN and prefix.endswith(".eagle_linear"):
        return "mtp_in"
    if "mtp" in prefix or "lm_head" in prefix or "logits" in prefix:
        return None
    if prefix.endswith(".self_attn.wqkv_gate"):
        t = "gdp_in"
    elif prefix.endswith(".self_attn.qkv_proj"):
        # round 12: SparseMQA qkv / o_proj and the routed latent projections reach the INT4 path only with
        # VLLM_ML5_KEEP_ATTN=0 / VLLM_ML5_KEEP_LATENT=0; then INT4 for decode + MXFP8 twin for prefill
        t = "attn"
    elif prefix.endswith(".self_attn.o_proj"):
        # GDP output projection (K=1536); the SparseMQA o_proj has K=4096
        t = "attn" if layer is not None and getattr(layer, "input_size", 0) == 4096 else "gdp_out"
    elif prefix.endswith(".routed_expert_down_proj") or prefix.endswith(".routed_expert_up_proj"):
        t = "latent"
    elif prefix.endswith(".shared_experts.w1") or prefix.endswith(".shared_experts.w2"):
        t = "shared"
    elif prefix.endswith(".mlp.w1") or prefix.endswith(".mlp.w2"):
        t = "dense"
    else:
        return None
    return t if t in TARGETS else None


class _Mx8Twin(torch.nn.Module):
    """A detached MXFP8 linear (weight [N, K] e4m3, scale [N, K/32] E8M0) on Humming's W8A8 GEMM."""

    def __init__(self, q: torch.Tensor, s: torch.Tensor, partition_sizes: list[int],
                 params_dtype: torch.dtype) -> None:
        super().__init__()
        from vllm.model_executor.kernels.linear.mxfp8.humming import (
            HummingMxfp8LinearKernel,
        )
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_linear_layer_to_humming_standard,
            get_humming_linear_compute_config,
            prepare_humming_linear_layer_config,
            quant_key_to_input_schema,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic,
        )
        from vllm.utils.humming import create_humming_locks

        N, K = q.shape
        self.input_size = self.input_size_per_partition = K
        self.output_size = self.output_size_per_partition = N
        self.output_partition_sizes = (
            list(partition_sizes) if sum(partition_sizes) == N else [N]
        )
        self.params_dtype = params_dtype
        self.has_bias = False
        # replace_parameter() rebinds .data (frees the source) for "online" layers
        self.quant_method = SimpleNamespace(uses_meta_device=True)
        w = torch.nn.Parameter(q, requires_grad=False)
        w.input_dim, w.output_dim = 1, 0
        sc = torch.nn.Parameter(s.view(torch.float8_e8m0fnu), requires_grad=False)
        sc.input_dim, sc.output_dim = 1, 0
        self.register_parameter("weight", w)
        self.register_parameter("weight_scale", sc)
        convert_linear_layer_to_humming_standard(
            self, {"weight": "weight", "weight_scale": "weight_scale"}
        )
        self.layer_config = prepare_humming_linear_layer_config(
            self,
            HummingMxfp8LinearKernel.weight_quant_config,
            input_schema=quant_key_to_input_schema(kMxfp8Dynamic),
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(q.device)
        self.tuning_config = humming_tuning(self.layer_config, self.compute_config, False, N, K)

    def run(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.humming import (
            apply_humming_linear,
        )

        out = apply_humming_linear(
            self,
            x,
            skip_bias_add=True,
            layer_config=self.layer_config,
            compute_config=self.compute_config,
            locks=self.locks,
            tuning_config=self.tuning_config,
        )
        return out if bias is None else out + bias

    def run_q(self, xq: torch.Tensor, xs: torch.Tensor, xs2: torch.Tensor | None = None) -> torch.Tensor:
        """round 9: the GEMM on an already quantized input (e4m3 [M, K] + E8M0 per 32 as int32
        [M, K / 128], the layout of Humming's process_input), so no process_input launch."""
        return _humming_q(self, xq, xs, xs2)


def _humming_q(tw, xq: torch.Tensor, xs: torch.Tensor, xs2: torch.Tensor | None) -> torch.Tensor:
    from vllm.model_executor.layers.quantization.utils.humming.linear import get_live_param
    from vllm.utils.humming import humming_forward

    return humming_forward(
        tw.layer_config,
        inputs=xq,
        weight=tw.weight,
        weight_scale=get_live_param(tw, "weight_scale"),
        zero_point=get_live_param(tw, "zero_point"),
        bias=get_live_param(tw, "zero_bias"),
        weight_scale_2=get_live_param(tw, "weight_scale_2"),
        input_scale=xs,
        input_scale_2=xs2,
        hadamard_block_size=tw.weight_schema.hadamard_block_size,
        locks=tw.locks,
        compute_config=tw.compute_config,
        tuning_config=tw.tuning_config,
    )


def _hq_capable(tw) -> bool:
    """The twin's GEMM takes process_input's default layout (no Hadamard, K-major scales)."""
    import json

    hb = tw.weight_schema.hadamard_block_size
    cc = tw.compute_config
    cc = json.loads(cc) if isinstance(cc, str) and cc else (cc or {})
    return (hb is None or hb <= 1) and not cc.get("use_m_major_input_scale", False)


@torch.no_grad()
def quantize_mxfp8_rows(weight: torch.Tensor, device: torch.device,
                        rows: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] bf16 -> e4m3 [N, K], E8M0 uint8 [N, K/32] (2^ceil(log2(amax/448)), chunked)."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _mxfp8_e4m3_quantize_torch,
    )

    N, K = weight.shape
    q = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=device)
    s = torch.empty((N, K // 32), dtype=torch.uint8, device=device)
    for r in range(0, N, rows):
        wq, ws = _mxfp8_e4m3_quantize_torch(weight[r : r + rows].to(device))
        q[r : r + rows].copy_(wq)
        s[r : r + rows].copy_(ws.view(-1, K // 32))
        del wq, ws
    return q, s


class _Fp4Twin(torch.nn.Module):
    """A detached NVFP4 linear (packed e2m1 [N, K/2], e4m3 scale [N, K/16], FP32 global scale) on Humming's
    W4A4 GEMM with dynamic per-16 / per-token NVFP4 activations."""

    def __init__(self, packed: torch.Tensor, s: torch.Tensor, gs: torch.Tensor,
                 params_dtype: torch.dtype) -> None:
        super().__init__()
        from vllm.model_executor.kernels.linear.nvfp4.humming import (
            HummingNvFp4LinearKernel,
        )
        from vllm.model_executor.layers.quantization.utils.humming import (
            get_humming_linear_compute_config,
            prepare_humming_linear_layer_config,
            quant_key_to_input_schema,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kNvfp4DynamicToken,
        )
        from vllm.utils.humming import create_humming_locks

        N, K2 = packed.shape
        K = 2 * K2
        self.input_size = self.input_size_per_partition = K
        self.output_size = self.output_size_per_partition = N
        self.output_partition_sizes = [N]
        self.params_dtype = params_dtype
        self.has_bias = False
        self.quant_method = SimpleNamespace(uses_meta_device=True)
        for name, t in (("weight_packed", packed), ("weight_scale", s), ("weight_global_scale", gs)):
            prm = torch.nn.Parameter(t, requires_grad=False)
            if t.dim() == 2:
                prm.input_dim, prm.output_dim = 1, 0
            self.register_parameter(name, prm)
        self.layer_config = prepare_humming_linear_layer_config(
            self,
            HummingNvFp4LinearKernel.weight_quant_config,
            input_schema=quant_key_to_input_schema(kNvfp4DynamicToken),
            allow_input_schema_fallback=False,
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(packed.device)
        self.tuning_config = humming_tuning(self.layer_config, self.compute_config, True, N, K)

    def run(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.humming import (
            apply_humming_linear,
        )

        out = apply_humming_linear(
            self,
            x,
            skip_bias_add=True,
            layer_config=self.layer_config,
            compute_config=self.compute_config,
            locks=self.locks,
            tuning_config=self.tuning_config,
        )
        return out if bias is None else out + bias

    def run_q(self, xq: torch.Tensor, xs: torch.Tensor, xs2: torch.Tensor | None = None) -> torch.Tensor:
        """round 9: the GEMM on a pre-quantized NVFP4 input (e2m1 [M, K / 2], e4m3 per 16 as
        int32 [M, K / 64], FP32 token scale [M, 1]: process_input's layout)."""
        return _humming_q(self, xq, xs, xs2)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e2m1_round(v: torch.Tensor, lut: torch.Tensor, mid: torch.Tensor) -> torch.Tensor:
    """|v| <= 6 (float) -> e2m1 code (uint8, sign bit 8), round to nearest, ties to the even code."""
    a = v.abs()
    c = torch.bucketize(a, mid)
    tie = (c < 7) & (c % 2 == 1) & (a == mid[c.clamp(max=6)])
    c = torch.where(tie, c + 1, c)
    return c.to(torch.uint8) | ((v < 0).to(torch.uint8) << 3)


@torch.no_grad()
def quantize_nvfp4_rows(weight: torch.Tensor, device: torch.device, mode: str = "mse", rows: int = 1024,
                        global_scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[N, K] bf16 -> packed e2m1 uint8 [N, K/2] (low nibble = even k), e4m3 [N, K/16], FP32 [1] with
    W ~ e2m1 * scale / global (the compressed-tensors convention Humming reads); global: chosen here unless given."""
    N, K = weight.shape
    lut = torch.tensor(_E2M1, device=device)
    mid = (lut[1:] + lut[:-1]) / 2
    amax = torch.zeros((), device=device)
    for r in range(0, N, rows):
        amax = torch.maximum(amax, weight[r : r + rows].to(device).float().abs().max())
    gs = 448.0 * 6.0 / amax.clamp(min=1e-12) if global_scale is None else global_scale
    packed = torch.empty((N, K // 2), dtype=torch.uint8, device=device)
    scale = torch.empty((N, K // 16), dtype=torch.float8_e4m3fn, device=device)
    wq = torch.zeros((), dtype=torch.float64, device=device)
    qq = torch.zeros((), dtype=torch.float64, device=device)
    facs = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75) if mode == "mse" else (1.0,)
    for r in range(0, N, rows):
        w = weight[r : r + rows].to(device).float()
        n = w.shape[0]
        g = (w * gs).view(n, K // 16, 16)
        base = g.abs().amax(-1) / 6.0
        cands = [(base * f).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn) for f in facs]
        if mode == "mse":
            up = base.clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn)
            upn = (up.view(torch.uint8) + (up.float() < base).to(torch.uint8)).clamp(max=126)
            cands.append(upn.view(torch.float8_e4m3fn))
        best_err = best_s = best_q = None
        for sc in cands:
            sf = sc.float().clamp(min=1e-12).unsqueeze(-1)
            q = _e2m1_round((g / sf).clamp(-6.0, 6.0), lut, mid)
            d = lut[(q & 7).long()] * (1.0 - 2.0 * (q >> 3).float()) * sf
            err = (d - g).square().sum(-1)
            if best_err is None:
                best_err, best_s, best_q = err, sc, q
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                best_s = torch.where(m, sc.view(torch.uint8), best_s.view(torch.uint8)).view(torch.float8_e4m3fn)
                best_q = torch.where(m.unsqueeze(-1), q, best_q)
        q = best_q.view(n, K)
        packed[r : r + n] = q[:, 0::2] | (q[:, 1::2] << 4)
        scale[r : r + n] = best_s
        d = (lut[(best_q & 7).long()] * (1.0 - 2.0 * (best_q >> 3).float()) * best_s.float().unsqueeze(-1)).view(n, K) / gs
        wq += (w.double() * d.double()).sum()
        qq += d.double().square().sum()
        del w, g, base, cands, best_err, best_s, best_q, q, d
    if global_scale is not None:
        return packed, scale, global_scale
    alpha = (wq / qq.clamp(min=1e-30)).float()  # Frobenius-optimal per-tensor factor: W ~ alpha * Q
    return packed, scale, (gs / alpha).reshape(1).float()


class _Mx8TwinMixin:
    """INT4 online method + MXFP8 twin for calls with >= trunk_fused.MIN_TOKENS rows."""

    _mx8: _Mx8Twin | None = None
    _mx8_target: str = "?"
    _mx8_key: int = -1
    _mx8_n: int = 0
    _fp4: bool = False
    _tiles: bool = False  # the twin is a trunk_fused.TileTwin (which takes no plain rows: not in the MTP drafter)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight = self.get_weight_for_quantization(layer)  # type: ignore[attr-defined]
        if (
            weight.dim() == 2
            and weight.shape[1] % 128 == 0
            and weight.dtype in (torch.bfloat16, torch.float16)
            and not getattr(layer, "online_lm_head_tied_weight", False)
        ):
            dev = (
                weight.device
                if weight.is_cuda
                else torch.device("cuda", torch.cuda.current_device())
            )
            self._tiles = self._tiles and getattr(layer, "_ml5_wide_input", False)
            if self._fp4:
                packed, s4, gs4 = quantize_nvfp4_rows(weight, dev, FP4_SCALE)
                nbytes = packed.numel() + s4.numel()
                self._mx8 = (
                    trunk_fused.TileTwin(packed, s4, gs4) if self._tiles
                    else _Fp4Twin(packed, s4, gs4, getattr(layer, "params_dtype", torch.bfloat16)))
                del packed, s4, gs4
            else:
                q, s = quantize_mxfp8_rows(weight, dev)
                nbytes = q.numel() + s.numel()
                self._mx8 = trunk_fused.TileTwin(q, s) if self._tiles else _Mx8Twin(
                    q,
                    s,
                    list(getattr(layer, "output_partition_sizes", [weight.shape[0]])),
                    getattr(layer, "params_dtype", torch.bfloat16),
                )
                del q, s
            self._mx8_n = int(weight.shape[0])
            self._mx8_key = len(_REGISTRY)  # registered before torch.compile traces apply()
            if WIDE_HQ and (self._tiles or _hq_capable(self._mx8)) and getattr(layer, "tp_size", 1) == 1:
                # round 9: the wide norm may hand this layer its input pre-quantized
                layer._ml5_hq = (3 if self._fp4 else 2, trunk_fused.MIN_TOKENS)
            _REGISTRY.append((self, layer))
            _stats["layers"] += 1
            _stats["bytes"] += nbytes
            bt = _stats["by_target"]
            tname = self._mx8_target + ("/fp4" if self._fp4 else "")
            bt[tname] = bt.get(tname, 0) + nbytes
            if _stats["layers"] == 1 or _stats["layers"] % 16 == 0:
                logger.info(
                    "TRUNK_MX8: %d twins, %.3f GiB (%s); prefill MXFP8 at >= %d tokens",
                    _stats["layers"],
                    _stats["bytes"] / 2**30,
                    ", ".join(f"{k} {v / 2**30:.3f}" for k, v in sorted(bt.items())),
                    trunk_fused.MIN_TOKENS,
                )
        super().process_weights_after_loading(layer)  # type: ignore[misc]

    def apply(self, layer: torch.nn.Module, x: torch.Tensor,
              bias: torch.Tensor | None = None) -> torch.Tensor:
        key = self._mx8_key
        if key < 0:
            return super().apply(layer, x, bias)  # type: ignore[misc]
        # The INT4-vs-MXFP8 choice depends on the row count. Under torch.compile a Python branch on the
        # symbolic batch size would be specialized at trace time (vLLM does not re-check guards), so the
        # choice is made inside one opaque custom op (eager calls bypass the dispatcher).
        if getattr(x, "hq_mode", 0):
            # round 9: Humming input from the wide norm (wide_hq.HummingQAct)
            return _trunk_hq_linear_op(x.normed, x.data, x.scale, x.ts, bias, key, self._mx8_n)
        return _trunk_mx8_linear_op(x, bias, key, self._mx8_n)

    def _apply_int4(self, layer, x, bias):
        return super().apply(layer, x, bias)  # type: ignore[misc]


_REGISTRY: list = []


def _trunk_mx8_linear_impl(x: torch.Tensor, bias: torch.Tensor | None, key: int,
                           n: int) -> torch.Tensor:
    method, layer = _REGISTRY[key]
    if x.numel() >= trunk_fused.MIN_TOKENS * x.shape[-1]:
        if not _stats.get("dispatched"):
            _stats["dispatched"] = True
            logger.info("TRUNK_MX8: first MXFP8 dispatch (%d rows, %s)", x.numel() // x.shape[-1],
                        method._mx8_target)
        return method._mx8.run(x, bias)
    return method._apply_int4(layer, x, bias)


def _trunk_mx8_linear_fake(x: torch.Tensor, bias: torch.Tensor | None, key: int,
                           n: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], n))


direct_register_custom_op(
    "ml5_trunk_mx8_linear", _trunk_mx8_linear_impl, fake_impl=_trunk_mx8_linear_fake
)
_trunk_mx8_linear_op = eager_bypass_custom_op("ml5_trunk_mx8_linear", _trunk_mx8_linear_impl)


def _trunk_hq_linear_impl(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, ts: torch.Tensor,
                          bias: torch.Tensor | None, key: int, n: int) -> torch.Tensor:
    """Same row-count rule as wide_hq's norm op: from trunk_fused.MIN_TOKENS rows on, q/s/ts hold the input."""
    method, layer = _REGISTRY[key]
    if x.shape[0] >= trunk_fused.MIN_TOKENS:
        # a GEMM that also does the next pass's work (trunk_fused.py), when it takes this batch
        fused = getattr(layer, "_ml5_prefill_gemm", None)
        out = None if fused is None else fused(method._mx8, q, s, ts)
        if out is None:
            out = method._mx8.run_q(q, s.view(torch.int32), ts if method._fp4 else None)
        return out if bias is None else out + bias
    return method._apply_int4(layer, x, bias)


def _trunk_hq_linear_fake(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, ts: torch.Tensor,
                          bias: torch.Tensor | None, key: int, n: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], n))


direct_register_custom_op(
    "ml5_trunk_hq_linear", _trunk_hq_linear_impl, fake_impl=_trunk_hq_linear_fake
)
_trunk_hq_linear_op = eager_bypass_custom_op("ml5_trunk_hq_linear", _trunk_hq_linear_impl)


from vllm.model_executor.layers.quantization.online import int4 as _int4  # noqa: E402


class Int4G32Mx8PrefillMethod(_Mx8TwinMixin, Int4PerGroup32AsymLMHeadMethod):
    pass


class Int4G16Mx8PrefillMethod(_Mx8TwinMixin, Int4PerGroup16AsymLMHeadMethod):
    pass


class Int4G64Mx8PrefillMethod(_Mx8TwinMixin, _int4.Int4PerGroup64AsymLMHeadMethod):
    pass


class Int4G128Mx8PrefillMethod(_Mx8TwinMixin, _int4.Int4PerGroup128AsymLMHeadMethod):
    pass


# round 12: VLLM_ML5_INT4_GROUP_BY_TARGET="gdp_in=128,shared=64" -> INT4 group size per twin target (gdp_in, gdp_out,
# shared, dense, mtp_in); other targets keep VLLM_ML5_INT4_GROUP_SIZE.
_GROUP_BY_TARGET = {
    kv.split("=")[0].strip(): int(kv.split("=")[1])
    for kv in os.environ.get("VLLM_ML5_INT4_GROUP_BY_TARGET", "").split(",") if "=" in kv
}


def make_method(group_size: int, prefix: str, layer=None):
    group_size = _GROUP_BY_TARGET.get(target_of(prefix, layer) or "?", group_size)
    m = {16: Int4G16Mx8PrefillMethod, 64: Int4G64Mx8PrefillMethod,
         128: Int4G128Mx8PrefillMethod}.get(group_size, Int4G32Mx8PrefillMethod)()
    m._mx8_target = target_of(prefix, layer) or "?"
    # round 8: FP4 targets may also name one projection of a group (shared_w1, dense_w2, ...)
    if m._mx8_target in FP4_TARGETS or f"{m._mx8_target}_{prefix.rsplit('.', 1)[-1]}" in FP4_TARGETS:
        import re

        mi = re.search(r"layers\.(\d+)\.", prefix)
        m._fp4 = mi is None or int(mi.group(1)) >= FP4_SKIP
    m._tiles = trunk_fused.wants_tiles(m._mx8_target, prefix)
    return m


def summary() -> dict:
    return {"layers": _stats["layers"], "gib": _stats["bytes"] / 2**30,
            "by_target_gib": {k: v / 2**30 for k, v in _stats["by_target"].items()}}
