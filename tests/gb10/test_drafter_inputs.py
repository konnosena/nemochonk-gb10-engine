# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Speculative decoding on top of the prefill-trunk flags: the MTP drafter reads rows the trunk itself may not need.

Runs the engine on dummy weights, in a process of its own because the flags are read at import. Needs a family-120 GPU
with 5 GB free and the csrc_gb10 kernels built for it.
"""

import json
import multiprocessing
import runpy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="needs a family-120 GPU",
)

ROOT = Path(__file__).parents[2]
PATTERN = "M-MM*E" + "M" * 17 + "MEM"  # the drafter's taps are the mixer inputs of blocks 3 (*) and 21 (ME)
# Steps of 4096 tokens: their warm-up reserves the workspace that a 300-token MoE needs.
PROMPTS = (300, 600)  # tokens: the drafter's MLP sees every row below 512, then each request's last one


def params() -> dict:
    dsa = {"topk": 128, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False,
           "norm_eps": 1e-6, "fp8_indexer": True}  # fmt: skip
    return {
        "dim": 3072, "n_layers": len(PATTERN), "head_dim": 256, "hidden_dim": 4096, "n_heads": 16, "n_kv_heads": 1,
        "rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": 4096, "tied_embeddings": False,
        "max_position_embeddings": 32768, "nope": "nope", "unemb_logits_in_fp32": True,
        "hybrid_layer_pattern": PATTERN, "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
        "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
                                       "retention": {"init": 0.999, "max_forget": 0.1}}},
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
                "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3},
        "dsa": dsa | {"fp8_kv_cache": True, "sharing": ",".join("full" if c == "*" else "off" for c in PATTERN)},
        "mtp": {"n_layers": 1, "depth": 3, "target_activation_layers": "-1", "norm_strategy": "megatron",
                "is_moe": True, "nope": "nope", "shortcut_moe": True,
                "dsa": dsa | {"fp8_kv_cache": False, "sharing": None}},
        "moe": {"num_experts": 32, "num_experts_per_tok": 10, "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
                "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "score", "experts_fake_quant": "mxfp4"},
        "converted": {"PackMxfp4RoutedExperts": True},
        "quantization": {"qformat_weight": "fp8_e4m3", "qformat_act": "fp8_e4m3", "qscheme_weight": "BLOCK",
                         "qscheme_act": "BLOCK", "block_size_in": 32, "block_size_out": 1,
                         "use_ue8m0_for_qscales": True, "quantize_attn_projections": True,
                         "quantize_indexer_q_projection": True},
    }  # fmt: skip


def prefill_and_check_taps(model: str, flag: str) -> None:
    """Every row of both taps is written by the prefill that the drafter follows."""
    import os

    serve_env = runpy.run_path(str(ROOT / "benchmarks/gb10/tiny_engine.py"))["serve_env"]
    script = (ROOT / "scripts/serve_gb10.sh").read_text(encoding="utf-8")
    os.environ.update(serve_env(script, None))
    os.environ.update({"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_ML5_MTP_TAPS": "1", flag: "1"})
    from vllm import LLM, SamplingParams
    from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8

    llm = LLM(
        model, skip_tokenizer_init=True, config_format="mistral", load_format="dummy", max_model_len=4096,
        max_num_batched_tokens=4096, max_num_seqs=4, gpu_memory_utilization=0.9, enable_prefix_caching=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    )  # fmt: skip
    assert {"gdp_in/fp4", "shared/fp4"} <= set(trunk_mx8._stats["by_target"]), "no prefill twins: the flag does nothing"
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    taps = worker.get_model().model.mtp_taps
    for tokens in PROMPTS:
        taps.fill_(float("nan"))
        llm.generate(
            {"prompt_token_ids": [i % 4096 for i in range(tokens)]},
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False),
        )
        mean_square = taps[:tokens].float().square().mean(-1)
        assert ((mean_square - 1).abs() < 0.02).all(), f"{tokens} tokens: {mean_square.isnan().sum(0)} rows not written"


@pytest.mark.parametrize("flag", ["VLLM_ML5_DECAY_BETA_FP4", "VLLM_ML5_W1_FUSE"])
def test_drafter_gets_its_taps_and_prefills_its_own_mlp(tmp_path, flag):
    (tmp_path / "params.json").write_text(json.dumps(params()))
    save_file({}, tmp_path / "consolidated.safetensors")  # marks the Mistral format
    process = multiprocessing.get_context("spawn").Process(target=prefill_and_check_taps, args=(str(tmp_path), flag))
    process.start()
    process.join()
    assert process.exitcode == 0, "see the engine's output above"
