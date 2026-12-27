# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Makes head_moment.safetensors, the statistics by which lm_head_screen.py orders the columns of the lm_head.

  WARMUP=0 SPEC=0 EXTRA_ENV="RUN_SCRIPT=scripts/make_head_moment.py" scripts/serve_gb10.sh
  mv WORK_DIR/head_moment.safetensors DRAFTER_DIR/

These are the mean and the second moment of the hidden states before the lm_head, over parts of the TEXTS in this
repository and over what the model answers to the TASKS about them. Runs in the container of serve_gb10.sh.
"""

import argparse
import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # the model lives in this process
os.environ["VLLM_ML5_HEAD_SCREEN"] = ""  # screened steps would bypass compute_logits

import torch

from vllm import LLM, SamplingParams
from vllm.models.mistral.mistral_large5.nvidia.lm_head_screen import save_moment

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TEXTS = (
    "README.md",
    "docs/design/model_runner_v2.md",
    "docs/features/speculative_decoding/README.md",
    "vllm/config/model.py",
    "scripts/bench_gb10.py",
    "scripts/ab_ja.txt",
)
TASKS = (
    "Summarize the main points of this text.",
    "Explain this text to a beginner, step by step.",
    "この文章の内容を日本語で詳しく説明してください。",
    "この文章をもとに、自由に日本語のエッセイを書いてください。",
    "Write a Python program that is related to this text, with comments and tests.",
)
PART = 3000  # characters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/model")
    parser.add_argument("--out", default="/work/head_moment.safetensors")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--kv-cache-memory-bytes", type=int, default=4 << 30)
    args = parser.parse_args()
    parts = []
    for name in TEXTS:
        with open(os.path.join(ROOT, name), encoding="utf-8") as f:
            parts.append(f.read(2 * PART))
    llm = LLM(
        args.model,
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        max_model_len=8192,
        max_num_seqs=16,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        mm_encoder_attn_backend="TORCH_SDPA",
    )
    model = llm.llm_engine.model_executor.driver_worker.worker.get_model()
    size = model.config.get_text_config().hidden_size
    moment = torch.zeros(size, size, dtype=torch.float64, device="cuda")
    mean, rows = torch.zeros(size, dtype=torch.float64, device="cuda"), 0
    compute_logits = model.compute_logits

    def record(hidden: torch.Tensor) -> torch.Tensor | None:
        nonlocal rows
        h = hidden.double()
        moment.addmm_(h.T, h)
        mean.add_(h.sum(0))
        rows += len(h)
        return compute_logits(hidden)

    model.compute_logits = record
    halves = [p[i : i + PART] for p in parts for i in (0, PART)]
    # the logprobs of a prompt take the logits of all its tokens
    llm.generate(halves, SamplingParams(max_tokens=1, prompt_logprobs=1))
    print(f"{rows} rows of the texts")
    llm.chat(
        [[{"role": "user", "content": f"{task}\n\n{half}"}] for half in halves for task in TASKS],
        [
            SamplingParams(temperature=1.0, min_p=0.005, seed=i, max_tokens=args.max_tokens)
            for i in range(len(halves) * len(TASKS))
        ],
    )
    save_moment(args.out, moment / rows, mean / rows)
    os.chmod(args.out, 0o644)  # written by root in the container
    print(f"{rows} rows -> {args.out}")


if __name__ == "__main__":
    main()
