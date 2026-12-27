# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified in 2026 by NemoChonk GB10 contributors for NVIDIA GB10 serving; see NOTICE.
# Includes modifications Copyright 2026 Tech2wild, licensed under the Apache License,
# Version 2.0; see NOTICE.
"""Fused MoE utilities for Humming."""

import json
import os
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
import vllm.utils.humming as _hm
from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_globalize_align_block_size import (
    fused_globalize_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.model_executor.layers.fused_moe.moe_output import (
    permuted_moe_output,
    route_major_moe_output,
)
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    MoEPermuteScratch,
    get_moe_permute_scratch,
    moe_permute,
    moe_permute_unpermute_supported,
    moe_prepare_scatter,
    moe_unpermute,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    INT4_DTYPE,
    INT8_DTYPE,
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt8DynamicTokenSym,
    kInt8Static,
    kInt8StaticChannelSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp6E2M3Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4Static,
    kStaticTensorScale,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming
from vllm.utils.platform_utils import num_compute_units

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.utils.humming import (
        HummingMoEQuantConfig,
    )
    from vllm.utils.humming import (
        GemmType as HummingGemmType,
    )
    from vllm.utils.humming import (
        LayerConfig as HummingLayerConfig,
    )


logger = init_logger(__name__)


def _is_humming_quant_method() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    return (
        vllm_config is not None
        and vllm_config.model_config is not None
        and vllm_config.model_config.quantization == "humming"
    )


def _is_supported_wna16_weight_key(weight_key: QuantKey | None) -> bool:
    if weight_key is None or weight_key.scale2 is not None:
        return False

    group_shape = weight_key.scale.group_shape
    if not (
        group_shape == GroupShape.PER_CHANNEL
        or (group_shape.row == 1 and group_shape.col > 0)
    ):
        return False

    dtype = weight_key.dtype
    if dtype in (INT4_DTYPE, INT8_DTYPE, torch.uint8):
        return True

    return (
        isinstance(dtype, ScalarType)
        and dtype.is_integer()
        and not dtype.is_signed()
        and 2 <= dtype.size_bits <= 8
    )


def get_humming_moe_gemm_type(moe_config: FusedMoEConfig | None = None) -> str:
    env_gemm_type: str | None = envs.VLLM_HUMMING_MOE_GEMM_TYPE
    if env_gemm_type is not None and env_gemm_type.lower() != "auto":
        env_gemm_type = env_gemm_type.lower()
        if env_gemm_type == "grouped":
            gemm_type = "grouped_contiguous"
        else:
            gemm_type = env_gemm_type
    elif moe_config is not None and moe_config.moe_parallel_config.use_ep:
        gemm_type = "grouped_contiguous"
    else:
        gemm_type = "indexed"

    logger.info_once(f"Using {gemm_type} gemm for humming moe")  # noqa
    return gemm_type


def _humming_fp8_weight_schema(
    layer: "RoutedExperts", weight: torch.Tensor, weight_scale: torch.Tensor
) -> dict[str, Any]:
    """Build the humming weight schema from the canonical on-device fp8/mxfp8
    tensors (scale dtype/shape, block size), not the producing quant method."""
    # mxfp8: e8m0 group-32 scales (stored as uint8 bytes or e8m0). humming has
    # no compressed-tensors mxfp8 loader; its modelopt schema fits both sources.
    if weight_scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        return {"quant_method": "modelopt", "quant_algo": "mxfp8"}

    if hasattr(layer, "w13_weight_scale_inv"):
        assert hasattr(layer, "weight_block_size")
        return {"quant_method": "fp8", "weight_block_size": layer.weight_block_size}

    # fp8 (e4m3): recover the strategy from the scale layout (block from
    # weight_block_size, else channel vs tensor by per-expert scale count).
    config: dict[str, Any] = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "type": "float",
        "num_bits": 8,
        "symmetric": True,
    }
    weight_block_size = getattr(layer, "weight_block_size", None)
    num_experts, num_output = weight.shape[0], weight.shape[-2]
    if weight_block_size is not None:
        config["strategy"] = "block"
        config["block_structure"] = list(weight_block_size)
    elif weight_scale.numel() >= num_experts * num_output:
        config["strategy"] = "channel"
    else:
        config["strategy"] = "tensor"
    return config


class HummingExpertsBase(mk.FusedMoEExpertsModular):
    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            humming_moe_input_schema,
            stage_moe_weights_for_humming,
        )

        from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as _sw2

        sw2_tensors = None
        if _sw2.ENABLED and w2_weight.dtype == torch.uint8 and w2_weight.dim() == 3:
            # k-major copy of the checkpoint MXFP4 bytes (exact); Humming W2 is freed below
            sw2_tensors = _sw2.to_kmajor(w2_weight, w2_weight_scale)
        stage_moe_weights_for_humming(
            layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale
        )
        convert_to_humming_moe_kernel_format(
            layer,
            quant_config={"quant_method": "mxfp4"},
            input_schema=humming_moe_input_schema(activation_key),
            allow_input_schema_fallback=False,
        )
        if sw2_tensors is not None:
            _sw2.install(layer, *sw2_tensors)
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            getattr(layer, "w13_bias", None),
            getattr(layer, "w2_bias", None),
        )

    quant_config: "HummingMoEQuantConfig"

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            stage_moe_weights_for_humming,
        )
        from vllm.model_executor.utils import move_parameter, set_kernel_parameter

        scale_name = stage_moe_weights_for_humming(
            layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
        )
        convert_to_humming_moe_kernel_format(
            layer, quant_config=_humming_fp8_weight_schema(layer, w13, w13_scale)
        )
        if scale_name == "weight_scale_inv":
            # One param under both names: the loaded `_inv` holds the runtime scale.
            for prefix in ("w13", "w2"):
                scale = layer._parameters.pop(f"{prefix}_weight_scale").data
                move_parameter(
                    layer, f"{prefix}_{scale_name}", f"{prefix}_weight_scale"
                )
                set_kernel_parameter(layer, f"{prefix}_weight_scale", scale)
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        humming_quant_config = cast("HummingMoEQuantConfig", quant_config)
        self.humming_configs: dict[str, HummingLayerConfig] = {
            "w13": humming_quant_config.w1_humming_config,
            "w2": humming_quant_config.w2_humming_config,
        }
        self.locks = create_humming_locks(moe_config.device)
        self.num_experts = moe_config.num_local_experts
        self.global_num_experts = moe_config.num_experts
        self.quant_config = humming_quant_config
        self.init_humming_moe()

        if self.is_batched():
            assert max_num_tokens is not None and num_dispatchers is not None

        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    def init_humming_moe(self):
        from vllm.utils.humming import get_heuristics_config

        self._init_buffer_layout()

        self.compute_config = {
            "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
            "use_f16_accum": envs.VLLM_HUMMING_USE_F16_ACCUM,
            "gemm_type": self.humming_gemm_type().value,
        }
        self.w13_tuning_config = get_heuristics_config(
            layer_config=self.humming_configs["w13"],
            use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=self.humming_gemm_type(),
        )
        self.w2_tuning_config = get_heuristics_config(
            layer_config=self.humming_configs["w2"],
            use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=self.humming_gemm_type(),
        )
        # round 12: VLLM_ML5_MOE_W1_BM16=n (0 = off) -> W1 calls with more than n routed slots take
        # 16-row align blocks where the heuristic picks 8: at 32 decode rows (320 slots, ~105 experts) 6 experts per
        # layer hold more than 8 slots and their W1 weights were streamed twice (MoE prune stats extra_block_reads).
        # Default 128: W1 at c32 815 -> 769 us per layer, at c16 552 -> 534 (prof r12hp vs r12dp / r12d0); the sw2 call
        # re-aligns with 8-row blocks (+4 us per layer).
        bm16 = int(os.environ.get("VLLM_ML5_MOE_W1_BM16", "128") or 0)
        if bm16 > 0:
            table = []
            for lo, hi, cfg in self.w13_tuning_config:
                if hi <= bm16 or cfg.get("block_shape", [0])[0] != 8:
                    table.append([lo, hi, cfg])
                    continue
                if lo < bm16:
                    table.append([lo, bm16, cfg])
                    lo = bm16
                c = dict(cfg)
                c["block_shape"] = [16, *cfg["block_shape"][1:]]
                c["warp_shape"] = [16, *cfg["warp_shape"][1:]]
                table.append([lo, hi, c])
            self.w13_tuning_config = table
            logger.info_once("VLLM_ML5_MOE_W1_BM16=%d: w13 tuning table %s", bm16, json.dumps(table))
        self.compute_config_str = json.dumps(self.compute_config)
        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)
        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)

    def _init_buffer_layout(self) -> None:
        """Precompute the M-independent part of `get_buffer_metas`."""
        dtypes = _hm.dtypes
        w13_config = self.humming_configs["w13"]
        w2_config = self.humming_configs["w2"]
        gate_up_dim = w13_config.shape_n - w13_config.pad_shape_n
        intermediate_dim = w2_config.shape_k - w2_config.pad_shape_k
        hidden_dim = w13_config.shape_k - w13_config.pad_shape_k
        assert isinstance(self.num_experts, int)
        assert isinstance(gate_up_dim, int)
        assert isinstance(intermediate_dim, int)
        assert isinstance(hidden_dim, int)

        torch_dtype_map = {
            dtypes.float16: torch.float16,
            dtypes.bfloat16: torch.bfloat16,
            dtypes.float32: torch.float32,
            dtypes.float8e3m4: torch.uint8,
            dtypes.float8e4m3: torch.float8_e4m3fn,
            dtypes.float8e5m2: torch.float8_e5m2,
            dtypes.int8: torch.int8,
            dtypes.int4: torch.uint8,
            dtypes.float4e0m3: torch.uint8,
            dtypes.float4e2m1: torch.uint8,
        }

        def packed_width(key: str, width: int, num_bits: int) -> int:
            if num_bits != 4:
                return width
            if width % 2 != 0:
                raise ValueError(
                    f"Int4 packing requires last dimension to be even, "
                    f"got {width} for buffer '{key}'"
                )
            return width // 2

        self._gate_up_dim = gate_up_dim
        self._intermediate_dim = intermediate_dim
        self._hidden_dim = hidden_dim
        self._indexed_input = self.humming_gemm_type() == _hm.GemmType.INDEXED
        self._gate_up_input_width = packed_width(
            "quanted_gate_up_input", hidden_dim, w13_config.a_dtype.num_bits
        )
        self._down_input_width = packed_width(
            "quanted_down_input", intermediate_dim, w2_config.a_dtype.num_bits
        )
        self._a_torch_dtype = torch_dtype_map[w13_config.a_dtype]
        self._c_torch_dtype = torch_dtype_map[w13_config.c_dtype]
        self._down_a_torch_dtype = torch_dtype_map[w2_config.a_dtype]
        from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as _sw2

        if _sw2.ENABLED and self._down_a_torch_dtype != torch.bfloat16:
            # dev: with MXFP8 routed activations (VLLM_ML5_MOE_A8) the Humming W2 config
            # asks for an e4m3 down input, but SPARSE_W2 replaces Humming W2: its decode kernel reads
            # BF16 h and the SW2_A8 prefill path carves e4m3 h + E8M0 scales out of the same bytes.
            # Keep the BF16-sized buffer (same workspace as without A8).
            self._down_a_torch_dtype = torch.bfloat16
            self._down_input_width = intermediate_dim

    def process_input(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        quanted_input: torch.Tensor | None,
        input_scale: torch.Tensor | None = None,
        expert_tokens: torch.Tensor | None = None,
        activation: MoEActivation | None = None,
        scatter_idx: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        from vllm.model_executor.layers.quantization.utils.humming.activation import (
            get_humming_activation,
        )

        if input_scale is not None:
            assert scatter_idx is None
            if activation is not None:
                raise ValueError("Cannot apply activation to prequantized input")
            return inputs, input_scale, None

        quant_config = self.quant_config
        config = self.humming_configs[sublayer_name]
        prefix = "w1" if sublayer_name == "w13" else "w2"
        mode = config.input_quant_mode
        hadamard_block_size = getattr(quant_config, f"{prefix}_hadamard_block_size")
        has_input_processing = (
            mode.should_quantize
            or (hadamard_block_size is not None and hadamard_block_size > 1)
            or activation is not None
            or scatter_idx is not None
            or num_valid_tokens is not None
        )
        if not has_input_processing:
            # may_process_input would return the inputs unchanged, without scales.
            return inputs, None, None

        activation_kwargs = {}
        if activation is not None:
            activation_kwargs = get_humming_activation(
                activation, self.activation_config
            )

        scale = getattr(quant_config, f"{prefix}_input_scale")
        scale2 = getattr(quant_config, f"{prefix}_input_scale_2")
        layout = "grouped_mask" if self.is_batched() else "normal"
        if scatter_idx is not None:
            layout = "scatter"

        # Module attribute, not a function-level import: importing from the lazy
        # facade inside a hot function costs a failed `__path__` lookup per call.
        inputs, group_scales, token_scales = _hm.may_process_input(
            config,
            inputs=inputs,
            outputs=quanted_input,
            token_scales=scale2 if mode.has_secondary_scale else scale,
            hadamard_block_size=hadamard_block_size,
            layout=layout,
            expert_tokens=expert_tokens if layout == "grouped_mask" else None,
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
            **activation_kwargs,
        )
        input_scale = group_scales if mode.has_group_scale else token_scales
        input_scale_2 = token_scales if mode.has_secondary_scale else None
        return inputs, input_scale, input_scale_2

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as _sw2

        super().process_weights_after_loading(layer)
        sw2 = getattr(layer, "sw2_weight", None)
        self._sw2 = (sw2, layer.sw2_scale) if sw2 is not None else None
        self._fpf_w1 = getattr(layer, "w13_weight", None)  # SW2_FUSED_WS eligibility before the first apply
        self._fpf7_scales = None
        if _sw2.FUSED_PF and _sw2.FUSED_V7 and self._sw2 is not None:
            self._fpf7_scales = _sw2.v7_scale_max(layer.w13_weight_scale, layer.sw2_scale)
        self._sw2_cuda_ok = getattr(layer, "_sw2_cuda_ok", False)
        self._cap_name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None)

    def humming_forward(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor | None,
        outputs: torch.Tensor,
        input_scale_2: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        index = 1 if sublayer_name == "w13" else 2
        return _hm.humming_forward(
            self.humming_configs[sublayer_name],
            inputs=inputs,
            weight=weight,
            weight_scale=getattr(self.quant_config, f"w{index}_scale"),
            zero_point=getattr(self.quant_config, f"w{index}_zp"),
            bias=getattr(self.quant_config, f"w{index}_bias"),
            weight_scale_2=getattr(self.quant_config, f"g{index}_alphas"),
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=outputs,
            locks=self.locks,
            **kwargs,
        )

    def _get_permute_scratch(self) -> MoEPermuteScratch | None:
        if not moe_permute_unpermute_supported():
            return None

        return get_moe_permute_scratch(
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
            device=torch.device(self.moe_config.device),
        )

    def get_global_valid_shape_m(self, topk_ids: torch.Tensor):
        ctx = get_forward_context()
        if ctx.dp_metadata is not None:
            num_tokens = ctx.dp_metadata.num_tokens_across_dp_cpu.sum().item()
            return num_tokens * self.moe_config.experts_per_token

        return topk_ids.size(0) * topk_ids.size(1)

    def estimate_local_valid_shape_m(self, topk_ids: torch.Tensor):
        # estimate shape_m for kernel tuning
        global_valid_shape_m = self.get_global_valid_shape_m(topk_ids)
        num_experts = self.num_experts
        global_num_experts = self.global_num_experts
        return math.ceil(global_valid_shape_m * num_experts / global_num_experts)

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        raise NotImplementedError

    @classmethod
    def is_batched(cls) -> bool:
        return cls.activation_format().is_batched

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        # Humming runs the input schema its weights are converted with. The
        # Humming quant method, VLLM_HUMMING_INPUT_QUANT_CONFIG and the W4A8
        # (INT4), MXFP4 and MXFP6 paths supply one; the FP8/NVFP4/MXFP8/INT8 oracles
        # convert checkpoint weights for unquantized activations.
        if (
            envs.VLLM_HUMMING_INPUT_QUANT_CONFIG
            or weight_key in (kInt4Static, kMxfp4Static, kMxfp6E2M3Static)
            or _is_supported_wna16_weight_key(weight_key)
            or _is_humming_quant_method()
        ):
            return activation_key
        return None

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if (
            activation_key is not None
            and activation_key.scale == kNvfp4Dynamic.scale
            and activation_key.dtype == kNvfp4Dynamic.dtype
            and activation_key.scale2 is not None
            and not activation_key.scale2.static
            and activation_key.scale2.group_shape == GroupShape.PER_TOKEN
            and activation_key.scale2.dtype == torch.float32
        ):
            activation_key = replace(activation_key, scale2=kStaticTensorScale)
        SUPPORTED_W_A = [
            (kMxfp4Static, None),
            (kMxfp4Static, kMxfp4Dynamic),
            (kMxfp4Static, kMxfp8Dynamic),
            (kMxfp4Static, kFp8DynamicTokenSym),
            # MXFP4 weight (group-32 e8m0) with block-FP8 activation
            # (group-128 float32). Runs via WGMMA software dequant, so it
            # works on Hopper (SM90/H200) as well as Blackwell.
            (kMxfp4Static, kFp8Dynamic128Sym),
            # Packed MXFP6 E2M3 weight (compressed-tensors mxfp6-pack-quantized).
            (kMxfp6E2M3Static, None),
            (kMxfp6E2M3Static, kMxfp8Dynamic),
            (kNvfp4Static, None),
            (kNvfp4Static, kFp8DynamicTokenSym),
            (kMxfp8Static, None),
            (kMxfp8Static, kFp8DynamicTokenSym),
            (kFp8StaticChannelSym, None),
            (kFp8StaticChannelSym, kFp8DynamicTokenSym),
            (kFp8Static128BlockSym, None),
            (kFp8Static128BlockSym, kFp8DynamicTokenSym),
            (kInt4Static, None),
            (kInt4Static, kFp8DynamicTokenSym),
            (kInt8Static, None),
            (kInt8Static, kFp8DynamicTokenSym),
            # Checkpoint-driven (weight, activation) pairs the dense/MoE oracles
            # pass. Humming defers input quant (see expects_unquantized_inputs),
            # so the activation key does not constrain support.
            # fp8 (compressed-tensors / native / modelopt)
            (kFp8StaticChannelSym, kFp8StaticTensorSym),
            (kFp8StaticChannelSym, kFp8Dynamic128Sym),
            (kFp8StaticTensorSym, None),
            (kFp8StaticTensorSym, kFp8DynamicTokenSym),
            (kFp8StaticTensorSym, kFp8StaticTensorSym),
            (kFp8StaticTensorSym, kFp8Dynamic128Sym),
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            # int8 (compressed-tensors w8a8 / experts_int8)
            (kInt8StaticChannelSym, None),
            (kInt8StaticChannelSym, kInt8DynamicTokenSym),
            # nvfp4 (compressed-tensors / modelopt / quark)
            (kNvfp4Static, kNvfp4Dynamic),
            # mxfp8 (compressed-tensors / modelopt / online)
            (kMxfp8Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A or (
            activation_key in (None, kFp8DynamicTokenSym, kInt8DynamicTokenSym)
            and _is_supported_wna16_weight_key(weight_key)
        )

    def _prequantizes_dispatch_activation(self) -> bool:
        """Whether the prepare/finalize step should quantize activations before
        the (EP all-to-all) dispatch instead of leaving it to Humming.

        This is enabled only for block-FP8 (group-128) activations: quantizing
        to FP8 before dispatch sends FP8 rather than BF16 over the interconnect,
        and Humming then consumes the pre-quantized FP8 + scale directly (see
        the apply() methods, which forward the dispatch scale into
        HummingExpertsBase.process_input, which is a
        no-op when an input scale is already supplied). The scale layout
        produced by vLLM's block-FP8 quantization ([M, K // 128] float32,
        row-major) matches what the Humming WGMMA grouped GEMM expects.
        """
        quant_config = self.quant_config
        return (
            quant_config.is_block_quantized
            and quant_config.quant_dtype == current_platform.fp8_dtype()
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        """Whether the prepare/finalize step should defer input quantization to
        the experts (by setting defer_input_quant=True and passing unquantized
        inputs).

        Humming normally quantizes inputs internally via
        HummingExpertsBase.process_input() in apply(), so we defer quantization
        (return True) to avoid quantizing twice -- once in prepare and once in
        Humming's apply().

        The exception is block-FP8 (group-128) activations, which are quantized
        before the dispatch to save interconnect bandwidth (see
        _prequantizes_dispatch_activation): for those we must NOT defer.
        """
        return not self._prequantizes_dispatch_activation()

    @staticmethod
    def _supports_current_device() -> bool:
        platform = current_platform
        return (
            has_humming()
            and platform.is_cuda()
            and platform.has_device_capability((7, 5))
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return (
            apply_moe_activation_supported(activation)
            or activation == MoEActivation.CLAMPED_RELU2_NO_MUL
        )

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        meta1 = self.humming_configs["w13"]
        meta2 = self.humming_configs["w2"]

        assert meta1.num_experts == meta2.num_experts

        num_experts = meta1.num_experts
        top_k = topk_ids.size(1)
        assert w1.size(0) == num_experts
        assert w2.size(0) == num_experts

        if not self.is_batched():
            num_tokens = a1.size(0)
            assert topk_ids.size(0) == num_tokens
        else:
            assert a1.dim() == 3
            assert a1.size(0) == num_experts
            num_tokens = a1.size(1)

        intermediate_dim = meta2.shape_k - meta2.pad_shape_k
        hidden_dim = meta1.shape_k - meta1.pad_shape_k
        return meta1.num_experts, num_tokens, intermediate_dim, hidden_dim, top_k

    def get_buffer_metas(self, M: int, topk: int, activation: MoEActivation):
        num_experts = self.num_experts
        gate_up_dim = self._gate_up_dim
        intermediate_dim = self._intermediate_dim
        K = self._hidden_dim
        assert intermediate_dim == self.adjust_N_for_activation(gate_up_dim, activation)

        # hidden_states
        # -> quanted_gate_up_input (Hadamard + optional quantization)
        # -> gate_up_output
        # -> quanted_down_input (activation + Hadamard + optional quantization)
        # -> down_output
        # (-> output) (if not is_batched)
        # Neighboring nodes are required to utilize distinct workspaces.
        # The final output buffer is supplied by the modular kernel and may
        # alias workspace1.

        output_shape: tuple[int, ...]
        down_output_shape: tuple[int, ...]
        is_batched = self.is_batched()
        if self._fused_ws_small(M, activation):
            # round 4 (SW2_FUSED_WS): the fused prefill kernel needs only its W2 output
            # [M * topk, K] (carried in "gate_up_output", workspace2) and the final output: no [M * topk, 4096]
            # BF16 buffers (1.3 GB at 8192 tokens; the shared workspace keeps its peak size)
            c_dtype = self._c_torch_dtype
            rows = M * (topk + (self._fpf7_scales is not None))  # v7 keeps its quantized x behind the slots
            return {
                "gate_up_output": {"shape": (rows, K), "dtype": c_dtype},
                "output": {"shape": (M, K), "dtype": c_dtype},
            }, ["gate_up_output", "output"]
        if is_batched:
            max_num_tokens = self.max_num_tokens
            num_dispatchers = self.num_dispatchers
            assert max_num_tokens is not None and num_dispatchers is not None
            real_shape_m = num_experts * max_num_tokens * num_dispatchers
            input_shape_m = real_shape_m
            output_shape = (num_experts, max_num_tokens * num_dispatchers, K)
            down_output_shape = output_shape
        else:
            real_shape_m = M * topk
            input_shape_m = M if self._indexed_input else real_shape_m
            output_shape = (M, K)
            down_output_shape = (real_shape_m, K)

        c_dtype = self._c_torch_dtype
        buffer_metas = {
            "quanted_gate_up_input": {
                "shape": (input_shape_m, self._gate_up_input_width),
                "dtype": self._a_torch_dtype,
            },
            "gate_up_output": {
                "shape": (real_shape_m, gate_up_dim),
                "dtype": c_dtype,
            },
            "quanted_down_input": {
                "shape": (real_shape_m, self._down_input_width),
                "dtype": self._down_a_torch_dtype,
            },
            "down_output": {"shape": down_output_shape, "dtype": c_dtype},
            "output": {"shape": output_shape, "dtype": c_dtype},
        }

        required_buffers = [
            "quanted_gate_up_input",
            "gate_up_output",
            "quanted_down_input",
            "down_output",
        ]

        # batched moe use down_output as output
        if not is_batched:
            required_buffers.append("output")

        return buffer_metas, required_buffers

    def _workspace_shapes(self, M: int, topk: int, activation: MoEActivation):
        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)

        workspace1_nbytes = 0
        workspace2_nbytes = 0

        for index, name in enumerate(required_buffers[::-1]):
            buffer_meta = buffer_metas[name]
            nelement = math.prod(buffer_meta["shape"])
            nbytes = nelement * buffer_meta["dtype"].itemsize
            if index % 2 == 0:
                workspace1_nbytes = max(workspace1_nbytes, nbytes)
            else:
                workspace2_nbytes = max(workspace2_nbytes, nbytes)

        output_key = "down_output" if self.is_batched() else "output"
        output_shape = buffer_metas[output_key]["shape"]
        elem_size = self.moe_config.in_dtype.itemsize

        return (
            (workspace1_nbytes // elem_size,),
            (workspace2_nbytes // elem_size,),
            output_shape,
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        (n1,), (n2,), output_shape = self._workspace_shapes(M, topk, activation)
        if self._fused_ws_small(M, activation):
            # The largest step sizes the workspace for all others, but those of up to
            # MAX_TOKENS tokens do not take the fused path and need more per token.
            from vllm.models.mistral.mistral_large5.nvidia.sparse_w2 import MAX_TOKENS

            (m1,), (m2,), _ = self._workspace_shapes(MAX_TOKENS, topk, activation)
            n2 = max(n2, m1 + m2 - n1)
        return (n1,), (n2,), output_shape

    def prepare_buffers(
        self,
        workspace1: torch.Tensor,
        workspace2: torch.Tensor,
        M: int,
        topk: int,
        activation: MoEActivation,
    ) -> dict[str, torch.Tensor]:
        """Views of the intermediate buffers in the workspaces. The final
        output (`output`, or `down_output` when batched) is supplied by the
        modular kernel, so no view is made for it."""
        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)
        buffers = {}
        for index, name in enumerate(required_buffers[::-1]):
            if index == 0:
                continue
            buffer_meta = buffer_metas[name]
            workspace = workspace1 if index % 2 == 0 else workspace2
            workspace = workspace.view(buffer_meta["dtype"])
            buffers[name] = _resize_cache(workspace, buffer_meta["shape"])

        return buffers

    # Note: apply method is implemented by subclasses following the
    # standard FusedMoEExpertsModular.apply signature

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if (
            moe_config.activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            and moe_config.moe_backend != "humming"
        ):
            return False, "Humming runs CLAMPED_RELU2_NO_MUL only when requested"
        # Check the gemm type first: the base check warns about activation
        # quantization fallbacks of kernels it accepts.
        if cls._supports_current_device():
            assert hasattr(cls, "humming_gemm_type")
            gemm_type = cls.humming_gemm_type().value.lower()
            preferred_gemm_type = get_humming_moe_gemm_type(moe_config)
            if preferred_gemm_type.lower() != gemm_type:
                return False, (
                    f"preferred gemm type {preferred_gemm_type} != "
                    f"supported gemm type {gemm_type}"
                )
        return mk.FusedMoEExpertsModular.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )

    def apply_activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        valid_token_counts: torch.Tensor | None = None,
    ) -> None:
        activation_kwargs: dict[str, Any] = dict(
            activation=activation,
            input=input,
            output=output,
        )
        if valid_token_counts is not None:
            activation_kwargs["valid_token_counts"] = valid_token_counts
        self.activation(**activation_kwargs)


class HummingIndexedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.INDEXED

    def prepare_humming_moe_kwargs(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
    ) -> tuple[dict[str, Any], dict[str, Any], torch.Tensor | None]:
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        moe_block_size = None
        for min_shape_m, max_shape_m, config in self.w13_tuning_config:
            if valid_shape_m > min_shape_m and valid_shape_m <= max_shape_m:
                moe_block_size = config["block_shape"][0]
                break

        if moe_block_size is None:
            logger.warning_once(
                "No tuning config found for shape %s, using default block_size=64",
                valid_shape_m,
            )
            moe_block_size = 64

        use_scatter = False
        if expert_map is not None:
            num_sms = num_compute_units(topk_ids.get_device())
            use_scatter = topk_ids.numel() > 2 * num_sms

        # When DeepEP-v2 deferred globalization, fuse globalize + align + sort
        # into one launch (topk_ids globalized in place); else align only.
        rank_expert_offset = (
            expert_tokens_meta.rank_expert_offset
            if expert_tokens_meta is not None
            else None
        )
        psum = (
            expert_tokens_meta.psum_recv_per_rank
            if expert_tokens_meta is not None
            else None
        )
        if (
            current_platform.is_cuda()
            and rank_expert_offset is not None
            and psum is not None
        ):
            alignment = fused_globalize_align_block_size(
                recv_topk_idx=topk_ids,
                psum_recv_per_rank=psum,
                rank_expert_offset=rank_expert_offset,
                global_num_experts=self.global_num_experts,
                local_num_experts=self.num_experts,
                block_size=moe_block_size,
                return_scatter_idx=use_scatter,
            )
            _, sorted_ids, expert_ids, num_tokens_padded = alignment[:4]
            scatter_idx = alignment[4] if use_scatter else None
        else:
            alignment = moe_align_block_size(
                topk_ids=topk_ids,
                block_size=moe_block_size,
                num_experts=self.global_num_experts,
                expert_map=expert_map,
                ignore_invalid_experts=True,
                return_scatter_idx=use_scatter,
            )
            sorted_ids, expert_ids, num_tokens_padded = alignment[:3]
            scatter_idx = alignment[3] if len(alignment) == 4 else None

        moe_common_kwargs = {
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_tokens_padded": num_tokens_padded,
            "compute_config": self.compute_config_str,
            "valid_shape_m": valid_shape_m,
        }

        top_k = topk_ids.size(1)
        moe_kwargs1 = {"top_k": top_k, "tuning_config": self.w13_tuning_config_str}
        moe_kwargs2 = {"top_k": 1, "tuning_config": self.w2_tuning_config_str}
        moe_kwargs1.update(moe_common_kwargs)
        moe_kwargs2.update(moe_common_kwargs)

        self._last_block_m = moe_block_size
        w2_block_size = 64
        for lower, upper, config in self.w2_tuning_config:
            if lower < valid_shape_m <= upper:
                w2_block_size = config["block_shape"][0]
                break
        if w2_block_size != moe_block_size and getattr(self, "_sw2", None) is None:
            sorted_ids2, expert_ids2, num_tokens_padded2 = moe_align_block_size(
                topk_ids=topk_ids,
                block_size=w2_block_size,
                num_experts=self.global_num_experts,
                expert_map=expert_map,
                ignore_invalid_experts=True,
            )
            moe_kwargs2.update(
                sorted_ids=sorted_ids2,
                expert_ids=expert_ids2,
                num_tokens_padded=num_tokens_padded2,
            )

        return moe_kwargs1, moe_kwargs2, scatter_idx

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming indexed experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into the `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(
            topk_ids=topk_ids,
            expert_map=expert_map,
            expert_tokens_meta=expert_tokens_meta,
        )

        ws_small = "quanted_gate_up_input" not in buffers and "gate_up_output" in buffers
        if (
            getattr(self, "_sw2", None) is not None
            and a1q_scale is None
            and self._fused_pf_try(
                hidden_states, w1, activation, buffers, scatter_idx, topk_ids, topk_weights,
                expert_map, expert_tokens_meta, output,
            )
        ):
            return
        if ws_small:
            raise RuntimeError("SW2_FUSED_WS: workspaces sized for the fused prefill path, which declined the step")

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            **moe_kwargs1,
        )

        import os

        if _MOE_CAP_DIR:
            _moe_capture(self, hidden_states, topk_ids, topk_weights, buffers["gate_up_output"], w1)
        if getattr(self, "_sw2", None) is not None:
            # SPARSE_W2 owns the activation + W2 step (BF16 ReLU^2 -> sparse / dense BF16 W2, or
            # with SW2_A8 for M > SW2_MAX_TOKENS: fused ReLU^2 + MXFP8 quant -> W4A8 dense W2),
            # whatever input format the (freed) Humming W2 config was converted for.
            self._apply_sw2_step(
                activation, buffers, scatter_idx, topk_ids, topk_weights, expert_map,
                expert_tokens_meta, moe_kwargs1, output,
            )
            return

        w2_cfg = self.humming_configs["w2"]
        if (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            and not w2_cfg.input_quant_mode.should_quantize
            and scatter_idx is None
            and getattr(self.quant_config, "w2_hadamard_block_size", None) in (None, 1)
            and self.activation_config is not None
            and self.activation_config.activation_clamped_relu2_limit is not None
            and buffers["gate_up_output"].dtype == torch.bfloat16
            and buffers["quanted_down_input"].dtype == torch.bfloat16
            and os.environ.get("VLLM_ML5_FAST_MOE_ACT", "1").lower() in ("1", "true")
        ):
            from vllm.models.mistral.mistral_large5.nvidia.mlp import (
                _clamped_relu2_bf16_exact_into,
            )

            inputs = buffers["quanted_down_input"]
            _clamped_relu2_bf16_exact_into(
                buffers["gate_up_output"],
                inputs,
                float(self.activation_config.activation_clamped_relu2_limit),
            )
            input_scale = None
            input_scale_2 = None
        else:
            inputs, input_scale, input_scale_2 = self.process_input(
                "w2",
                inputs=buffers["gate_up_output"],
                quanted_input=buffers["quanted_down_input"],
                activation=activation,
                scatter_idx=scatter_idx,
            )

        from vllm.models.mistral.mistral_large5.nvidia import sw2_probe as _sw2p

        if _sw2p.PROBE and input_scale is None:
            _sw2p.probe_routed(inputs, topk_ids, self.num_experts)

        if getattr(self, "_sw2", None) is not None:
            self._apply_sparse_w2(
                inputs, input_scale, scatter_idx, topk_ids, topk_weights, expert_map,
                expert_tokens_meta, moe_kwargs1, buffers, output,
            )
            return

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"].view(-1, hidden_states.size(-1)),
            **moe_kwargs2,
        )

        # expert_map masks any non-local id; num_valid_tokens bounds the
        # persistent kernel to the real token rows [0, num_recv) so the padding
        # tail is never iterated (CUDA-graph-safe device scalar).
        valid_tokens = None
        if expert_tokens_meta and expert_tokens_meta.psum_recv_per_rank is not None:
            valid_tokens = expert_tokens_meta.psum_recv_per_rank[-1:]

        if self._uses_post_gemm2_hook(topk_ids.size(0)):
            if valid_tokens is not None:
                raise NotImplementedError(
                    "post_gemm2_hook does not support deferred-globalization dispatch."
                )
            self._run_post_gemm2_hook(
                route_major_moe_output(
                    buffers["down_output"], topk_weights, topk_ids, expert_map
                ),
                output,
            )
            return

        moe_fused_mul_sum(
            inputs=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            outputs=output,
            num_valid_tokens=valid_tokens,
        )


    def _fused_ws_small(self, M: int, activation) -> bool:
        """SW2_FUSED_WS=1: True when this step will take the fused prefill path, so the workspaces are sized
        for it alone (apply() raises if the path then declines the step)."""
        from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as _sw2

        if not (_sw2.FUSED_PF and _sw2.FUSED_WS) or M <= _sw2.MAX_TOKENS or self.is_batched():
            return False
        if getattr(self, "_sw2", None) is None or getattr(self, "_fpf_w1", None) is None:
            return False
        limit = (
            self.activation_config.activation_clamped_relu2_limit
            if self.activation_config is not None
            else None
        )
        return (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            and limit is not None
            and not self._uses_post_gemm2_hook(M)
            and self._fused_pf_ok(self._fpf_w1)
        )

    def _fused_pf_ok(self, w1) -> bool:
        """SW2_FUSED_PF preconditions that do not change between calls (checked once)."""
        ok = getattr(self, "_fpf_ok", None)
        if ok is not None:
            return ok
        cfg = repr(self.humming_configs.get("w13"))
        qc = self.quant_config
        s1 = getattr(qc, "w1_scale", None)
        reasons = []
        for tok in ("shape_n=4096", "shape_k=768", "pad_shape_n=0", "pad_shape_k=0", "b_dtype=float4e2m1",
                    "a_dtype=bfloat16", "bs_dtype=float8e8m0", "weight_scale_group_size=32,",
                    "weight_scale_group_size_n=0", "use_fused_e8m0_scale=False", "has_zero_point=False",
                    "has_bias=False", "use_packed_k_layout=False", "WeightScale2Type.NONE"):
            if tok not in cfg:
                reasons.append(tok)
        if not isinstance(w1, torch.Tensor) or w1.dtype != torch.int32 or tuple(w1.shape[1:]) != (48, 8192) \
                or not w1.is_contiguous():
            reasons.append(f"w1 {getattr(w1, 'dtype', None)} {tuple(getattr(w1, 'shape', ()))}")
        if s1 is None or s1.dtype != torch.float8_e8m0fnu or tuple(s1.shape) != (w1.shape[0], 24, 4096) \
                or not s1.is_contiguous():
            reasons.append(f"w1_scale {getattr(s1, 'dtype', None)} {tuple(getattr(s1, 'shape', ()))}")
        for k in ("w1_zp", "w1_bias", "g1_alphas"):
            if getattr(qc, k, None) is not None:
                reasons.append(k)
        hbs1 = getattr(qc, "w1_hadamard_block_size", None)
        if hbs1 is not None and hbs1 > 1:  # same test as process_input
            reasons.append(f"w1 hadamard {hbs1}")
        self._fpf_ok = not reasons
        if reasons:
            logger.warning("SW2_FUSED_PF disabled for this layer: %s", "; ".join(reasons))
        return self._fpf_ok

    def _fused_pf_try(
        self, x, w1, activation, buffers, scatter_idx, topk_ids, topk_weights, expert_map,
        expert_tokens_meta, output,
    ) -> bool:
        """SW2_FUSED_PF (M > SW2_MAX_TOKENS): W13 -> clamped ReLU^2 -> W2 in one CUDA kernel with MXFP8
        activations, then the top-k sum. Returns False (nothing done) when the step is not eligible."""
        from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as _sw2

        M = topk_ids.size(0)
        if not _sw2.FUSED_PF or M <= _sw2.MAX_TOKENS:
            return False
        limit = (
            self.activation_config.activation_clamped_relu2_limit
            if self.activation_config is not None
            else None
        )
        if (
            activation != MoEActivation.CLAMPED_RELU2_NO_MUL
            or limit is None
            or scatter_idx is not None
            or expert_map is not None
            or (expert_tokens_meta is not None and expert_tokens_meta.psum_recv_per_rank is not None)
            or self._uses_post_gemm2_hook(M)
            or topk_ids.dtype != torch.int32
            or topk_weights.dtype != torch.float32
            or x.dtype != torch.bfloat16
            or x.size(-1) != 768
            or x.stride(-1) != 1
            or not self._fused_pf_ok(w1)
        ):
            return False
        W, Sc = self._sw2
        v7 = M >= _sw2.FUSED_V7_MIN_M and self._fpf7_scales is not None
        bm = _sw2.v7_bm(M) if v7 else _sw2.fused_bm()
        sid, eid, ntp = moe_align_block_size(
            topk_ids, bm, self.global_num_experts, None, ignore_invalid_experts=True,
        )
        # W2 result into the (unused on this path) gate_up_output region of workspace2
        gu = buffers["gate_up_output"].view(-1)
        n_down = M * topk_ids.size(1) * output.size(-1)
        assert gu.dtype == torch.bfloat16 and n_down <= gu.numel()
        down = gu[:n_down].view(-1, output.size(-1))
        if v7:
            _sw2.fused_moe_prefill_v7(
                x, topk_weights, w1, self.quant_config.w1_scale, W, Sc, self._fpf7_scales, down,
                gu[n_down:], output, sid, eid, ntp, limit, bm=bm,
            )
            if _sw2.FUSED_V7_VARIANT & 1:
                return True
        else:
            _sw2.fused_moe_prefill(
                x, topk_ids.size(1), w1, self.quant_config.w1_scale.view(torch.uint8), W, Sc, down,
                sid, eid, ntp, float(limit),
            )
        moe_fused_mul_sum(
            inputs=down.view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=None,
            outputs=output,
        )
        return True

    def _apply_sw2_step(
        self, activation, buffers, scatter_idx, topk_ids, topk_weights, expert_map,
        expert_tokens_meta, moe_kwargs1, output,
    ) -> None:
        from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as _sw2
        from vllm.models.mistral.mistral_large5.nvidia import sw2_probe as _sw2p
        from vllm.models.mistral.mistral_large5.nvidia.mlp import (
            _clamped_relu2_bf16_exact_into,
        )

        gu = buffers["gate_up_output"]
        hbuf = buffers["quanted_down_input"]
        limit = (
            self.activation_config.activation_clamped_relu2_limit
            if self.activation_config is not None
            else None
        )
        import os

        reasons = []
        if activation != MoEActivation.CLAMPED_RELU2_NO_MUL:
            reasons.append(f"activation={activation}")
        if limit is None:
            reasons.append(f"limit=None (activation_config={self.activation_config})")
        if scatter_idx is not None:
            reasons.append("scatter")
        hbs = getattr(self.quant_config, "w2_hadamard_block_size", None)
        if hbs is not None and hbs > 1:
            reasons.append(f"hadamard {hbs}")
        if gu.dtype != torch.bfloat16 or hbuf.dtype != torch.bfloat16 or hbuf.shape != gu.shape:
            reasons.append(f"buffers gu={gu.dtype}{tuple(gu.shape)} h={hbuf.dtype}{tuple(hbuf.shape)}")
        if os.environ.get("VLLM_ML5_FAST_MOE_ACT", "1").lower() not in ("1", "true"):
            reasons.append("VLLM_ML5_FAST_MOE_ACT=0")
        M = topk_ids.size(0)
        w2_quantized = self.humming_configs["w2"].input_quant_mode.should_quantize
        own_prefill = (_sw2.FUSE_RELU2 or _sw2.A8 or _sw2.QMODE) and M > _sw2.MAX_TOKENS
        if reasons or (not w2_quantized and not own_prefill):
            # = the production SPARSE_W2 dispatch: Humming's own activation (+quant) into
            # quanted_down_input, then the sparse / dense BF16 W2 (which rejects a quantized input).
            # With MOE_A8 (W2 config asks for e4m3 input) only the paths below are valid.
            if reasons and not getattr(self, "_sw2_fallback_logged", False):
                self._sw2_fallback_logged = True
                logger.warning("SPARSE_W2: generic activation path (%s)", "; ".join(reasons))
            inputs, input_scale, _ = self.process_input(
                "w2", inputs=gu, quanted_input=hbuf, activation=activation,
                scatter_idx=scatter_idx,
            )
            if _sw2p.PROBE and input_scale is None:
                _sw2p.probe_routed(inputs, topk_ids, self.num_experts)
            self._apply_sparse_w2(
                inputs, input_scale, scatter_idx, topk_ids, topk_weights, expert_map,
                expert_tokens_meta, moe_kwargs1, buffers, output,
            )
            return
        if _sw2.QMODE and M > _sw2.MAX_TOKENS and not _sw2p.PROBE:
            self._apply_sparse_w2(
                gu, None, None, topk_ids, topk_weights, expert_map,
                expert_tokens_meta, moe_kwargs1, buffers, output, relu2_clamp=float(limit),
                qmode=_sw2.QMODE,
            )
            return
        if _sw2.A8 and M > _sw2.MAX_TOKENS:
            S, K = gu.shape
            raw = hbuf.view(-1).view(torch.uint8)
            hq = raw[: S * K].view(S, K)
            hs = raw[S * K : S * K + S * (K // 32)].view(S, K // 32)
            _sw2.relu2_mxfp8(gu, hq, hs, float(limit))
            self._apply_sparse_w2_a8(
                hq, hs, topk_ids, topk_weights, expert_map, expert_tokens_meta,
                moe_kwargs1, buffers, output,
            )
            return
        if _sw2.FUSE_RELU2 and M > _sw2.MAX_TOKENS and not _sw2p.PROBE:
            self._apply_sparse_w2(
                gu, None, None, topk_ids, topk_weights, expert_map,
                expert_tokens_meta, moe_kwargs1, buffers, output, relu2_clamp=float(limit),
            )
            return
        _clamped_relu2_bf16_exact_into(gu, hbuf, float(limit))
        if _sw2p.PROBE:
            _sw2p.probe_routed(hbuf, topk_ids, self.num_experts)
        self._apply_sparse_w2(
            hbuf, None, None, topk_ids, topk_weights, expert_map,
            expert_tokens_meta, moe_kwargs1, buffers, output,
        )

    def _apply_sparse_w2_a8(
        self, hq, hs, topk_ids, topk_weights, expert_map, expert_tokens_meta,
        moe_kwargs1, buffers, output,
    ) -> None:
        """SW2_A8 prefill: W4A8 dense W2 on the k-major MXFP4 layout + top-k weighted sum."""
        from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as _sw2

        if (
            expert_map is not None
            or (expert_tokens_meta is not None
                and expert_tokens_meta.psum_recv_per_rank is not None)
            or self._uses_post_gemm2_hook(topk_ids.size(0))
            or topk_ids.dtype != torch.int32
            or topk_weights.dtype != torch.float32
        ):
            raise NotImplementedError("SW2_A8: unsupported MoE configuration")
        W, Sc = self._sw2
        M = topk_ids.size(0)
        cfg = _sw2.dense_a8_cfg(M)
        if not _sw2.A8_SEEN:
            _sw2.A8_SEEN = True
            logger.info("SW2_A8: first W4A8 dense W2 call (M=%d, cfg %s)", M, cfg)
        if getattr(self, "_last_block_m", None) == cfg["BM"]:
            sid = moe_kwargs1["sorted_ids"]
            eid = moe_kwargs1["expert_ids"]
            ntp = moe_kwargs1["num_tokens_padded"]
        else:
            sid, eid, ntp = moe_align_block_size(
                topk_ids, cfg["BM"], self.global_num_experts, None,
                ignore_invalid_experts=True,
            )
        down = buffers["down_output"].view(-1, output.size(-1))
        _sw2.dense_w2_a8(hq, hs, W, Sc, down, sid, eid, ntp, cfg)
        moe_fused_mul_sum(
            inputs=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=None,
            outputs=output,
        )

    def _apply_sparse_w2(
        self, h, input_scale, scatter_idx, topk_ids, topk_weights, expert_map,
        expert_tokens_meta, moe_kwargs1, buffers, output, relu2_clamp=None, qmode=0,
    ) -> None:
        """SPARSE_W2: routed W2 + top-k sum on the k-major MXFP4 layout (Humming W2 freed)."""
        from vllm.models.mistral.mistral_large5.nvidia import sparse_w2 as _sw2

        if (
            input_scale is not None
            or scatter_idx is not None
            or h.dtype != torch.bfloat16
            or expert_map is not None
            or (expert_tokens_meta is not None
                and expert_tokens_meta.psum_recv_per_rank is not None)
            or self._uses_post_gemm2_hook(topk_ids.size(0))
            or topk_ids.dtype != torch.int32
            or topk_weights.dtype != torch.float32
        ):
            raise NotImplementedError("SPARSE_W2: unsupported MoE configuration")
        W, Sc = self._sw2
        M = topk_ids.size(0)
        bm = getattr(self, "_last_block_m", None)
        if M <= _sw2.MAX_TOKENS:
            if bm == _sw2.ALIGN_BS:
                sid = moe_kwargs1["sorted_ids"]
                eid = moe_kwargs1["expert_ids"]
                ntp = moe_kwargs1["num_tokens_padded"]
            else:
                sid, eid, ntp = moe_align_block_size(
                    topk_ids, _sw2.ALIGN_BS, self.global_num_experts, None,
                    ignore_invalid_experts=True,
                )
            _sw2.sparse_w2_sum(h, W, Sc, topk_weights, topk_ids, output, sid, eid, ntp)
            return
        use_cuda = (relu2_clamp is not None and not qmode and _sw2.CUDA_PF
                    and getattr(self, "_sw2_cuda_ok", False))
        if use_cuda:
            cfg = {"BM": _sw2.cuda_pf_bm(M)}
        else:
            cfg = _sw2.dense_q_cfg(M, qmode) if qmode else _sw2.dense_cfg(M)
        if bm == cfg["BM"]:
            sid = moe_kwargs1["sorted_ids"]
            eid = moe_kwargs1["expert_ids"]
            ntp = moe_kwargs1["num_tokens_padded"]
        else:
            sid, eid, ntp = moe_align_block_size(
                topk_ids, cfg["BM"], self.global_num_experts, None,
                ignore_invalid_experts=True,
            )
        if relu2_clamp is None:
            down = buffers["down_output"].view(-1, output.size(-1))
        else:
            # h is gate_up_output, and down_output aliases it (both start workspace2): put the W2 result
            # in the dead quanted_down_input region (workspace1) instead, past the bytes of `output`,
            # which the modular kernel may place at the start of workspace1.
            hb = buffers["quanted_down_input"].view(-1)
            off = (output.numel() + 127) // 128 * 128
            n_down = h.size(0) * output.size(-1)
            assert hb.dtype == h.dtype and off + n_down <= hb.numel()
            down = hb[off : off + n_down].view(-1, output.size(-1))
        if use_cuda:
            _sw2.cuda_dense_w2(h, W, Sc, down, sid, eid, ntp, cfg["BM"], relu2_clamp)
        elif qmode:
            _sw2.dense_w2_q(h, W, Sc, down, sid, eid, ntp, cfg, relu2_clamp, qmode)
        else:
            _sw2.dense_w2(h, W, Sc, down, sid, eid, ntp, cfg, relu2_clamp=relu2_clamp)
        moe_fused_mul_sum(
            inputs=down.view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=None,
            outputs=output,
        )


import os as _os

# round 4 (diagnostics, default off): save one routed-MoE call per token count M
# (W1 input, routing, W1 output, k-major W2) at MoE-layer ordinal VLLM_ML5_MOE_CAPTURE_LAYER.
_MOE_CAP_DIR = _os.environ.get("VLLM_ML5_MOE_CAPTURE", "")
_MOE_CAP_LAYER = int(_os.environ.get("VLLM_ML5_MOE_CAPTURE_LAYER", "9"))
_MOE_CAP_MIN_M = int(_os.environ.get("VLLM_ML5_MOE_CAPTURE_MIN_M", "1000"))
_moe_cap_cnt: dict = {}
_moe_cap_done: set = set()


def _moe_capture(self, x, topk_ids, topk_weights, gu, w1=None) -> None:
    M = topk_ids.size(0)
    if M < _MOE_CAP_MIN_M or torch.cuda.is_current_stream_capturing():
        return
    n = _moe_cap_cnt.get(M, 0)
    _moe_cap_cnt[M] = n + 1
    if n % 28 != _MOE_CAP_LAYER or M in _moe_cap_done:
        return
    _moe_cap_done.add(M)
    d = dict(x=x, topk_ids=topk_ids, topk_weights=topk_weights, gu=gu[: topk_ids.numel()],
             limit=torch.tensor(float(self.activation_config.activation_clamped_relu2_limit)))
    d = {k: v.detach().contiguous().cpu() for k, v in d.items()}
    d["name"] = str(getattr(self, "_cap_name", None))
    torch.save(d, _os.path.join(_MOE_CAP_DIR, f"moe_M{M}.pt"))
    if getattr(self, "_sw2", None) is not None and not _os.path.exists(
            _os.path.join(_MOE_CAP_DIR, "moe_w2.pt")):
        W, Sc = self._sw2
        torch.save(dict(W=W.cpu(), Sc=Sc.cpu(), name=d["name"]), _os.path.join(_MOE_CAP_DIR, "moe_w2.pt"))
    if w1 is not None and not _os.path.exists(_os.path.join(_MOE_CAP_DIR, "moe_w1.pt")):
        import dataclasses as _dc
        cfg = self.humming_configs["w13"]
        try:
            cfgd = {f.name: repr(getattr(cfg, f.name)) for f in _dc.fields(cfg)}
        except Exception:  # noqa: BLE001
            cfgd = {"repr": repr(cfg)}
        qc = self.quant_config
        extra = {k: getattr(qc, k) for k in ("w1_scale", "w1_zp", "w1_bias", "g1_alphas")}
        torch.save(dict(w1=w1.detach().cpu(), cfg=cfgd, cfg_repr=repr(cfg), name=d["name"],
                        **{k: (v.detach().cpu() if torch.is_tensor(v) else repr(v)) for k, v in extra.items()}),
                   _os.path.join(_MOE_CAP_DIR, "moe_w1.pt"))
    logger.info("MOE capture: M=%d name=%s", M, d["name"])


class HummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_CONTIGUOUS

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch. It is permuted alongside
        the tokens by moe_permute and forwarded to may_quant_input so Humming
        skips the redundant w13 quantization. The output is written into the
        `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input

        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        scratch = self._get_permute_scratch()
        if a1q_scale is None:
            assert scratch is not None
            scatter_metadata = moe_prepare_scatter(topk_ids, expert_map, scratch)
            expert_offsets, scatter_idx = scatter_metadata
            inv_perm = scatter_idx.flatten()
            # Bound the dynamic input quantization to the valid routes. Rows
            # past expert_offsets[-1] belong to non-local experts or to invalid
            # routes (e.g. -1 for padding tokens), with or without expert_map.
            num_valid_tokens = expert_offsets[-1:]
        else:
            # Prequantized inputs skip w13 quantization, so its buffer is free
            # to hold the permuted hidden states.
            permuted_hidden_states = buffers["quanted_gate_up_input"]
            assert permuted_hidden_states.dtype == hidden_states.dtype
            hidden_states, a1q_scale, expert_offsets, inv_perm, _ = moe_permute(
                hidden_states=hidden_states,
                a1q_scale=a1q_scale,
                topk_ids=topk_ids,
                n_expert=global_num_experts,
                n_local_expert=self.num_experts,
                expert_map=expert_map,
                permuted_hidden_states=permuted_hidden_states,
                scratch=scratch,
            )
            scatter_idx = None
            num_valid_tokens = None

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_offsets,
            compute_config=self.compute_config_str,
            tuning_config=self.w13_tuning_config_str,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            activation=activation,
            num_valid_tokens=expert_offsets[-1:],
        )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_offsets,
            compute_config=self.compute_config_str,
            tuning_config=self.w2_tuning_config_str,
        )

        if self._uses_post_gemm2_hook(topk_ids.size(0)):
            self._run_post_gemm2_hook(
                permuted_moe_output(
                    buffers["down_output"], topk_weights, topk_ids, expert_map, inv_perm
                ),
                output,
            )
            return

        moe_unpermute(
            out=output,
            permuted_hidden_states=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            inv_permuted_idx=inv_perm,
            expert_first_token_offset=expert_offsets,
        )


class BatchedHummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_MASKED

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming batched grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into the `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input
        assert expert_tokens_meta is not None

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        # Keep the (batched) block-FP8 scale row-aligned with the flattened
        # [num_experts * max_tokens, K] hidden states above.
        if a1q_scale is not None and a1q_scale.dim() == 3:
            a1q_scale = a1q_scale.view(-1, a1q_scale.size(-1))
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        expert_num_tokens = expert_tokens_meta.expert_num_tokens

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            expert_tokens=expert_num_tokens,
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=self.compute_config_str,
            tuning_config=self.w13_tuning_config_str,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            expert_tokens=expert_num_tokens,
            activation=activation,
        )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=output.view(-1, hidden_states.size(-1)),
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=self.compute_config_str,
            tuning_config=self.w2_tuning_config_str,
        )
