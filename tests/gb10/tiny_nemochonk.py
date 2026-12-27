# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Small NemoChonk-shaped targets, loaded with dummy weights, and a random DFlash2
drafter for them."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

PATTERN = "M-M-M*EMEMEM*EMEM-"
TARGET_LAYER_IDS = [5, 12, len(PATTERN)]
HIDDEN_SIZE = 512
WINDOW = 256
MASK_TOKEN_ID = 9

# The real model's widths outside dense MLPs and its quantization, for the released
# drafter.
WIDE_PATTERN = "M-*EME*EM-"
WIDE_TARGET_LAYER_IDS = [2, 4, 6, 8, len(WIDE_PATTERN)]
WIDE_TARGET = {
    "n_layers": len(WIDE_PATTERN),
    "hybrid_layer_pattern": WIDE_PATTERN,
    "dim": 3072,
    "hidden_dim": 1024,
    "n_heads": 16,
    "vocab_size": 262144,
    "gdp": {"n_qk_heads": 24, "n_v_heads": 24},
    "dsa": {
        "topk": 2048,
        "sharing": ",".join("full" if c == "*" else "off" for c in WIDE_PATTERN),
    },
    "moe": {
        "num_experts": 16,
        "num_experts_per_tok": 10,
        "expert_hidden_dim": 4096,
        "expert_latent_dim": 768,
        "experts_fake_quant": "mxfp4",
    },
    "converted": {"PackMxfp4RoutedExperts": True},
}


def write_target(
    path: Path, vocab_size: int = 4096, overrides: dict | None = None
) -> str:
    path.mkdir(parents=True, exist_ok=True)
    params = {
        "dim": HIDDEN_SIZE,
        "n_layers": len(PATTERN),
        "head_dim": 256,
        "hidden_dim": 1024,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 32768,
        "nope": "nope",
        "unemb_logits_in_fp32": True,
        "hybrid_layer_pattern": PATTERN,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 128,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": ",".join("full" if c == "*" else "off" for c in PATTERN),
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 512,
            "num_shared_experts": 1,
            "expert_latent_dim": 128,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "quantization": {
            "qformat_weight": "fp8_e4m3",
            "qformat_act": "fp8_e4m3",
            "qscheme_weight": "BLOCK",
            "qscheme_act": "BLOCK",
            "block_size_in": 32,
            "block_size_out": 1,
            "use_ue8m0_for_qscales": True,
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        },
    }
    for key, value in (overrides or {}).items():
        if isinstance(value, dict):
            params.setdefault(key, {}).update(value)
        else:
            params[key] = value
    (path / "params.json").write_text(json.dumps(params))
    # Marks the directory as Mistral format; it holds no tensors.
    save_file({}, path / "consolidated.safetensors")
    return str(path)


def write_drafter(path: Path, vocab_size: int = 4096) -> str:
    path.mkdir(parents=True, exist_ok=True)
    num_layers, mlp_size, num_heads, num_kv_heads, head_dim = 2, 1024, 4, 2, 128
    taps, num_groups, rank = 2, HIDDEN_SIZE // 16, 64
    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": mlp_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "vocab_size": vocab_size,
        "max_position_embeddings": 32768,
        "attention_bias": False,
        "tie_word_embeddings": False,
        "is_causal": True,
        "num_target_layers": len(PATTERN),
        "sliding_window": WINDOW,
        "use_sliding_window": True,
        "max_window_layers": num_layers,
        "layer_types": ["sliding_attention"] * num_layers,
        "dtype": "bfloat16",
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": MASK_TOKEN_ID,
            "target_layer_ids": TARGET_LAYER_IDS,
            "tap_mode": "readout",
            "conv_kernel_size": taps,
            "conv_group_size": 16,
            "selector_rank": rank,
            "selector_top_k": 32,
        },
    }
    (path / "config.json").write_text(json.dumps(config))

    shapes: dict[str, tuple[int, ...]] = {
        "fc.weight": (HIDDEN_SIZE, len(TARGET_LAYER_IDS) * HIDDEN_SIZE),
        "candidate_selector.hidden_projection.weight": (rank, HIDDEN_SIZE),
        "candidate_selector.predecessor_codebook": (vocab_size, rank),
        "candidate_selector.successor_codebook": (vocab_size, rank),
    }
    for i in range(num_layers):
        attn, mlp = f"layers.{i}.self_attn", f"layers.{i}.mlp"
        shapes |= {
            f"{attn}.q_proj.weight": (num_heads * head_dim, HIDDEN_SIZE),
            f"{attn}.k_proj.weight": (num_kv_heads * head_dim, HIDDEN_SIZE),
            f"{attn}.v_proj.weight": (num_kv_heads * head_dim, HIDDEN_SIZE),
            f"{attn}.o_proj.weight": (HIDDEN_SIZE, num_heads * head_dim),
            f"{mlp}.gate_proj.weight": (mlp_size, HIDDEN_SIZE),
            f"{mlp}.up_proj.weight": (mlp_size, HIDDEN_SIZE),
            f"{mlp}.down_proj.weight": (HIDDEN_SIZE, mlp_size),
        }
        for conv in ("attention_conv", "mlp_conv"):
            prefix = f"layers.{i}.{conv}"
            shapes[f"{prefix}.base_kernel"] = (2, taps, HIDDEN_SIZE)
            shapes[f"{prefix}.kernel_projection.weight"] = (
                2 * taps * num_groups,
                HIDDEN_SIZE,
            )
    generator = torch.Generator().manual_seed(0)
    tensors = {
        name: torch.randn(shape, generator=generator) * shape[-1] ** -0.5
        for name, shape in shapes.items()
    }
    # Pairwise scores with a standard deviation of about 1.
    for side in ("predecessor", "successor"):
        tensors[f"candidate_selector.{side}_codebook"] *= rank**0.25
    norms = ["hidden_norm", "norm"]
    for i in range(num_layers):
        norms += [f"layers.{i}.input_layernorm", f"layers.{i}.post_attention_layernorm"]
        for name in ("q_norm", "k_norm"):
            tensors[f"layers.{i}.self_attn.{name}.weight"] = torch.ones(head_dim)
    for name in norms:
        tensors[f"{name}.weight"] = torch.ones(HIDDEN_SIZE)
    save_file(
        {name: tensor.bfloat16() for name, tensor in tensors.items()},
        path / "model.safetensors",
    )
    return str(path)
