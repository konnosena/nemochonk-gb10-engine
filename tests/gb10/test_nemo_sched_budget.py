# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""NEMO_BUSY_BUDGET: whole-budget prefill steps on an idle server, short ones as soon as a request decodes."""

import json

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput

OPT = dict(
    architectures=["OPTForCausalLM"], model_type="opt", hidden_size=64, ffn_dim=64, num_hidden_layers=1,
    num_attention_heads=4, max_position_embeddings=32768, vocab_size=512, word_embed_proj_dim=64, torch_dtype="float16",
)  # fmt: skip


def step(scheduler) -> dict[str, int]:
    """Run one step; every request whose prompt is complete samples a token."""
    out = scheduler.schedule()
    ids = list(out.num_scheduled_tokens)
    reqs = [scheduler.requests[i] for i in ids]
    sampled = [[1] if r.num_computed_tokens >= r.num_prompt_tokens else [] for r in reqs]
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids, sampled_token_ids=sampled, logprobs=None, prompt_logprobs_dict={}, pooler_output=[]
        ),
    )
    return out.num_scheduled_tokens


@pytest.mark.parametrize("budget,busy_step", [(None, 4096), (1024, 1024)])
def test_busy_budget_caps_only_steps_with_a_decoder(monkeypatch, tmp_path, budget, busy_step):
    monkeypatch.setenv("NEMO_SCHED", "1")
    if budget:
        monkeypatch.setenv("NEMO_BUSY_BUDGET", str(budget))
    (tmp_path / "config.json").write_text(json.dumps(OPT))
    scheduler = create_scheduler(
        str(tmp_path), max_num_batched_tokens=4096, max_model_len=16384, skip_tokenizer_init=True
    )
    first, second = create_requests(2, num_tokens=6000, max_tokens=64)
    scheduler.add_request(first)
    assert step(scheduler) == {first.request_id: 4096}  # nobody decodes
    assert step(scheduler) == {first.request_id: 6000 - 4096}
    scheduler.add_request(second)
    assert step(scheduler) == {first.request_id: 1, second.request_id: busy_step - 1}
