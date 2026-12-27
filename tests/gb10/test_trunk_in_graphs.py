# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""The prefill-trunk flags next to PIECEWISE CUDA graphs of up to 384 tokens, as the server captures them for 64 requests
with two drafts each: short prompts that are prefilled together, in a replayed graph or just above the widest one, get
the scores and leave the recurrent states of an engine without the flags.

Runs both engines on dummy weights, in processes of their own because the flags are read at import. Needs a family-120
GPU with 5 GB free and the csrc_gb10 kernels built for it.
"""

import json
import multiprocessing
import os
import runpy

import torch
from safetensors.torch import save_file

from tests.gb10.test_drafter_inputs import ROOT, params, pytestmark  # noqa: F401

FLAGS = (
    "GDP_FUSE_IN", "GDP_FUSE_WY", "GDP_FUSE_NORM", "WIDE_S8", "W1_FUSE", "UP_W2_FUSE", "DECAY_BETA_FP4", "ROUTER_MX8",
    "SMQA_UNION", "WIDE_HQ_DSA",
)  # fmt: skip
PATTERN = "*M-MEM-"
WIDEST_GRAPH = 384
# Lengths of the prompts of one step; the capture runs on other numbers of sequences.
STEPS = [(97, 60, 90), (30,) * 11, (150, 101, 119), (260,), (5, 250), (200, 190), (333, 40, 300)]


def watch_states(gdp, states: list[torch.Tensor]) -> None:
    run = gdp._forward_core

    def watched(*args):
        run(*args)
        slots = gdp._metadata().prefill_state_indices.long()
        states.extend(x[slots].float().cpu() for x in (gdp._conv_state_and_weight()[0][:, :, :3], gdp.kv_cache[1]))

    gdp._forward_core = watched


def prefill(model: str, env: dict[str, str], file: str) -> None:
    """Save, per step, the first-token scores of the prompts and the conv and recurrent states of each GDP layer."""
    serve_env = runpy.run_path(str(ROOT / "benchmarks/gb10/tiny_engine.py"))["serve_env"]
    script = (ROOT / "scripts/serve_gb10.sh").read_text(encoding="utf-8")
    os.environ.update(serve_env(script, None) | {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"} | env)
    from vllm import LLM, SamplingParams
    from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8
    from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention

    llm = LLM(
        model, skip_tokenizer_init=True, config_format="mistral", load_format="dummy", max_model_len=4096,
        max_num_batched_tokens=4096, max_num_seqs=16, gpu_memory_utilization=0.9, enable_prefix_caching=False,
        max_logprobs=4096, compilation_config={"max_prefill_cudagraph_capture_tokens": WIDEST_GRAPH},
    )  # fmt: skip
    assert {"gdp_in/fp4", "shared/fp4"} <= set(trunk_mx8._stats["by_target"]), "no prefill twins: the flags do nothing"
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    assert worker.get_model().model.layers[1].s8_in == (env["VLLM_ML5_WIDE_S8"] == "1")
    gdps = [m for m in worker.get_model().modules() if isinstance(m, MistralGDPAttention)]
    eager, states = [], []
    for gdp in gdps:
        watch_states(gdp, states)
    # Rows of the steps that run the model's Python code: a replayed graph runs only the attention of the GDP layers.
    gdps[0].register_forward_hook(lambda module, args, output: eager.append(output.shape[0]))
    generator = torch.Generator().manual_seed(0)
    sampling = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False, logprobs=4096)
    steps = []
    for lengths in STEPS:
        prompts = [torch.randint(20, 4096, (n,), generator=generator).tolist() for n in lengths]
        eager.clear()
        states.clear()
        outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], sampling, use_tqdm=False)
        assert eager == ([sum(lengths)] if sum(lengths) > WIDEST_GRAPH else [])
        rows = [[o.outputs[0].logprobs[0][t].logprob for t in range(4096)] for o in outputs]
        steps.append((torch.tensor(rows), list(states)))
    torch.save(steps, file)


def difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / a.norm())


def test_prompts_prefilled_together(tmp_path):
    config = params() | {"n_layers": len(PATTERN), "hybrid_layer_pattern": PATTERN}
    config["dsa"]["sharing"] = ",".join("full" if c == "*" else "off" for c in PATTERN)
    del config["mtp"]
    # Select every expert and every token: the near-ties of dummy weights would amplify rounding differences.
    config["moe"]["num_experts_per_tok"] = config["moe"]["num_experts"]
    config["dsa"]["topk"] = 2048
    (tmp_path / "params.json").write_text(json.dumps(config))
    save_file({}, tmp_path / "consolidated.safetensors")  # marks the Mistral format
    # The reference has its prefill weights above the graphs too: below, both engines use the INT4 weights.
    reference = {"VLLM_ML5_TRUNK_MX8_MIN_TOKENS": str(WIDEST_GRAPH + 1)} | {f"VLLM_ML5_{f}": "0" for f in FLAGS}
    runs = []
    for env in (reference, {f"VLLM_ML5_{f}": "1" for f in FLAGS}):
        file = str(tmp_path / f"{len(env)}.pt")
        process = multiprocessing.get_context("spawn").Process(target=prefill, args=(str(tmp_path), env, file))
        process.start()
        process.join()
        assert process.exitcode == 0, "see the engine's output above"
        runs.append(torch.load(file))
    for lengths, (scores_0, states_0), (scores_1, states_1) in zip(STEPS, *runs, strict=True):
        scores = max(difference(a - a.mean(), b - b.mean()) for a, b in zip(scores_0, scores_1, strict=True))
        states = [max(map(difference, x, y)) for x, y in zip(states_0, states_1, strict=True)]
        assert max(scores, *states) < 0.1, f"prompts of {lengths} tokens: {scores=:.4f}, {states=}"
