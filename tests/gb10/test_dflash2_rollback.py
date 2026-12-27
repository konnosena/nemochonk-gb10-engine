# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Greedy output with DFlash2 drafts equals the target's own, on a small target
whose scores depend on its recurrent state: rejected drafts are rolled back, and
prompts that are prefilled together keep their own state."""

import pytest
import torch

from tests.gb10.test_dflash2 import (
    NUM_DRAFTS,
    VOCAB_SIZE,
    accepted_and_verified,
    generate,
    launch,
    pytestmark,  # noqa: F401
    random_prompts,
    shutdown,
)
from tests.gb10.tiny_nemochonk import write_drafter, write_target
from vllm import LLM, SamplingParams
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

# Longer than one prefill chunk and than the drafter's window.
PROMPTS = random_prompts([1, 40, 300, 2500], VOCAB_SIZE)


@torch.no_grad()
def set_recurrent_weights(llm: LLM) -> None:
    """Weights of a realistic size, with a memory of about 50 tokens. The +-1e-3 of
    dummy weights leave the scores independent of the recurrent state."""
    model = llm.llm_engine.model_executor.driver_worker.worker.get_model()
    generator = torch.Generator("cuda").manual_seed(0)
    for module in model.modules():
        if not isinstance(module, MistralGDPAttention):
            continue
        for name, weight in module.named_parameters():
            if weight.dim() > 1:
                weight.normal_(std=weight.shape[-1] ** -0.5, generator=generator)
            else:
                weight.fill_({"A_log": 0.0, "dt_bias": -4.0}.get(name, 1.0))


def greedy(llm: LLM, prompts: list[list[int]]) -> list[tuple[list[int], list]]:
    params = SamplingParams(
        temperature=0,
        max_tokens=96,
        ignore_eos=True,
        detokenize=False,
        logprobs=VOCAB_SIZE,
    )
    return [
        (list(out.token_ids), out.logprobs)
        for (out,) in (r.outputs for r in generate(llm, prompts, params))
    ]


def assert_same_scores(expected: list, actual: list) -> None:
    """Scores agree up to the first differing token. Ties in the sparse attention and
    the routing move the target's own scores by up to 5e-3 between batch shapes; a
    recurrent state that is off by one token moves them by 1.4e-2 or more."""
    for (tokens_0, scores_0), (tokens_1, scores_1) in zip(expected, actual):
        for token_0, token_1, a, b in zip(tokens_0, tokens_1, scores_0, scores_1):
            assert max(abs(a[t].logprob - b[t].logprob) for t in a) < 1e-2
            if token_0 != token_1:
                break


@pytest.fixture(scope="module")
def paths(tmp_path_factory) -> tuple[str, str]:
    root = tmp_path_factory.mktemp("dflash2")
    return (
        write_target(root / "target", VOCAB_SIZE),
        write_drafter(root / "drafter", VOCAB_SIZE),
    )


@pytest.fixture(scope="module")
def target_outputs(paths) -> list:
    llm = launch(paths[0], None)
    set_recurrent_weights(llm)
    outputs = [greedy(llm, [prompt])[0] for prompt in PROMPTS]
    shutdown(llm)
    return outputs


@pytest.fixture(scope="module")
def engine(target_outputs, paths):
    llm = launch(*paths)
    set_recurrent_weights(llm)
    yield llm
    shutdown(llm)


@pytest.mark.parametrize("concurrent", [False, True])
@pytest.mark.parametrize("error_rate", [None, 0.0, 0.1, 0.5])
def test_greedy_output_matches_target(
    engine, target_outputs, monkeypatch, error_rate, concurrent
):
    """Rolling back rejected drafts restores the target's state exactly.

    Random weights never agree on a token, so unless error_rate is None the
    drafts are the target's own output with that share of wrong tokens.
    """
    if error_rate is not None:
        generator = torch.Generator("cuda").manual_seed(0)
        texts = [
            torch.tensor(p + out[0] + [0] * 2 * NUM_DRAFTS, device="cuda")
            for p, out in zip(PROMPTS, target_outputs)
        ]
        order: dict[str, int] = {}
        propose = DFlashSpeculator.propose

        def propose_target_output(self, input_batch, *args, **kwargs):
            drafts = propose(self, input_batch, *args, **kwargs)
            for i, req_id in enumerate(input_batch.req_ids):
                text = texts[order.setdefault(req_id, len(order))]
                positions = self.sample_pos[i * NUM_DRAFTS :][:NUM_DRAFTS]
                tokens = text[positions.clamp(max=len(text) - 1)]
                wrong = torch.rand(NUM_DRAFTS, device="cuda", generator=generator)
                drafts[i] = (tokens + (wrong < error_rate)) % VOCAB_SIZE
            return drafts

        monkeypatch.setattr(DFlashSpeculator, "propose", propose_target_output)

    before, _ = accepted_and_verified(engine)
    if concurrent:
        outputs = greedy(engine, PROMPTS)
    else:
        outputs = [greedy(engine, [prompt])[0] for prompt in PROMPTS]

    assert_same_scores(target_outputs, outputs)
    if error_rate is not None:
        assert accepted_and_verified(engine)[0] - before > 20
