# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""DFlash2 drafting for NemoChonk through the real engine, on a small target with
dummy weights: drafts match a plain PyTorch drafter, and sampled output follows
the target's distribution. See test_dflash2_rollback.py for greedy output."""

import gc
import os
from collections import Counter
from pathlib import Path

# Read when the engine modules are imported.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_DFLASH_WINDOW_SKIP"] = "1"
os.environ["VLLM_SPEC_SKIP_K0"] = "1"
os.environ["VLLM_ML5_GDP_WY"] = "1"
os.environ["VLLM_ML5_GDP_CONV_FUSE"] = "1"
os.environ["VLLM_ML5_GDP_DEC_FUSED"] = "1"

import pytest
import torch

from tests.gb10.dflash2_reference import ReferenceDrafter
from tests.gb10.tiny_nemochonk import WINDOW, write_drafter, write_target
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    ),
    reason="NemoChonk's trimmed verification needs an SM120 GPU",
)

VOCAB_SIZE = 64
NUM_DRAFTS = 15


def launch(target: str, drafter: str | None, **kwargs) -> LLM:
    if drafter is not None:
        kwargs["speculative_config"] = {
            "method": "dflash",
            "model": drafter,
            "num_speculative_tokens": NUM_DRAFTS,
            "num_speculative_tokens_per_batch_size": [[1, 4, NUM_DRAFTS], [5, 64, 0]],
            "enable_adaptive_verification": True,
            "draft_sample_method": "probabilistic",
            "kv_cache_dtype": "auto",
            "draft_load_config": {"load_format": "auto"},
        }
    return LLM(
        model=target,
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=4096,
        max_num_batched_tokens=1024,
        max_logprobs=VOCAB_SIZE,
        performance_mode="interactivity",
        disable_log_stats=False,
        **{
            "gpu_memory_utilization": 0.4,
            "max_num_seqs": 8,
            "enable_prefix_caching": False,
            **kwargs,
        },
    )


def shutdown(llm: LLM) -> None:
    llm.llm_engine.engine_core.shutdown()
    del llm
    gc.collect()
    cleanup_dist_env_and_memory()


def random_prompts(lengths: list[int], vocab_size: int) -> list[list[int]]:
    generator = torch.Generator().manual_seed(0)
    return [
        torch.randint(20, vocab_size, (n,), generator=generator).tolist()
        for n in lengths
    ]


def generate(llm: LLM, prompts: list[list[int]], params) -> list:
    return llm.generate(
        [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False
    )


def accepted_and_verified(llm: LLM) -> tuple[int, int]:
    counts = {m.name: m.value for m in llm.get_metrics() if hasattr(m, "value")}
    return (
        counts["vllm:spec_decode_num_accepted_tokens"],
        counts["vllm:spec_decode_num_verified_tokens"],
    )


@pytest.fixture(scope="module")
def paths(tmp_path_factory) -> tuple[str, str]:
    root = tmp_path_factory.mktemp("dflash2")
    return (
        write_target(root / "target", VOCAB_SIZE),
        write_drafter(root / "drafter", VOCAB_SIZE),
    )


@pytest.fixture(scope="module")
def engine(paths):
    llm = launch(*paths)
    yield llm
    shutdown(llm)


def assert_drafts_match_reference(
    llm: LLM, drafter: Path, prompts: list[list[int]], monkeypatch, score_atol: float
) -> None:
    """Drafts equal those that a plain FP32 drafter makes from the target features
    of the whole sequence, up to a step whose two best scores nearly tie.

    score_atol covers the engine's BF16 arithmetic: rounding every result of the
    plain drafter to BF16 moves its scores as much.
    """
    model = llm.llm_engine.model_executor.driver_worker.worker.get_model()
    reference = ReferenceDrafter(
        drafter, model.model.embed_tokens.weight.cpu(), model.lm_head.weight.cpu()
    )
    propose = DFlashSpeculator.propose
    records = []
    features: list[torch.Tensor | None] = [None]

    def propose_and_record(
        self, input_batch, attn_metadata, slots, hidden, aux, *args, **kwargs
    ):
        drafts = propose(
            self, input_batch, attn_metadata, slots, hidden, aux, *args, **kwargs
        )
        n = input_batch.num_tokens
        positions = input_batch.positions[:n]
        rows = torch.cat([h[:n] for h in aux], dim=-1).cpu()
        old = features[0][: int(positions[0])] if int(positions[0]) else rows[:0]
        features[0] = torch.cat((old, rows))
        prompt_done = (
            input_batch.num_computed_tokens_np[0] + n >= input_batch.prefill_len_np[0]
        )
        if prompt_done and kwargs["num_speculative_tokens"]:
            start = int(self.input_buffers.positions[0])
            records.append(
                (
                    features[0][:start],
                    int(self.input_buffers.input_ids[0]),
                    drafts[0].tolist(),
                    self.candidate_sampler.scores[0].cpu(),
                )
            )
        return drafts

    monkeypatch.setattr(DFlashSpeculator, "propose", propose_and_record)
    params = SamplingParams(
        temperature=0, max_tokens=6, ignore_eos=True, detokenize=False
    )
    num_equal = 0
    for prompt in prompts:
        records.clear()
        generate(llm, [prompt], params)
        assert len(records) == 5
        for context, anchor, drafts, scores in records:
            expected, expected_scores = reference.draft(context, anchor)
            for step in range(NUM_DRAFTS):
                best = expected_scores[step].topk(2).values
                torch.testing.assert_close(
                    scores[step].max(), best[0], rtol=0, atol=score_atol
                )
                if drafts[step] != expected[step]:
                    assert best[0] - best[1] < 2 * score_atol
                    break
                num_equal += 1
    assert num_equal > len(prompts) * 5 * NUM_DRAFTS / 2


def scale_head(llm: LLM, logit_std: float) -> None:
    """Give the dummy LM head logits of the given spread."""
    params = SamplingParams(temperature=0, max_tokens=1, logprobs=VOCAB_SIZE)
    prompts = random_prompts([40], VOCAB_SIZE)
    ((out,),) = (r.outputs for r in generate(llm, prompts, params))
    std = torch.tensor([lp.logprob for lp in out.logprobs[0].values()]).std()
    model = llm.llm_engine.model_executor.driver_worker.worker.get_model()
    model.lm_head.weight.mul_(logit_std / std)


def test_drafts_match_reference(engine, paths, monkeypatch):
    prompts = random_prompts([1, 5, WINDOW + 40, 2500], VOCAB_SIZE)
    scale_head(engine, 2.0)
    assert_drafts_match_reference(
        engine, Path(paths[1]), prompts, monkeypatch, score_atol=0.3
    )


def assert_samples_follow_target(
    engine: LLM, prompt: list[int], temperature: float, min_p: float
) -> None:
    """Accepted, corrected and bonus tokens all follow the target's filtered
    distribution, given the tokens before them."""
    # The same spread after the temperature, so that drafts are accepted at any.
    scale_head(engine, 2.0 * temperature)
    num_samples, num_tokens = 6000, 4
    params = [
        SamplingParams(
            temperature=temperature,
            min_p=min_p,
            seed=seed,
            max_tokens=num_tokens,
            ignore_eos=True,
            detokenize=False,
        )
        for seed in range(num_samples)
    ]
    before = accepted_and_verified(engine)
    # Four at a time: more would schedule no drafts.
    samples = []
    for i in range(0, num_samples, 4):
        batch = generate(engine, [prompt] * 4, params[i : i + 4])
        samples += [tuple(r.outputs[0].token_ids) for r in batch]
    accepted, verified = (
        b - a for a, b in zip(before, accepted_and_verified(engine))
    )
    assert num_samples // 20 < accepted < verified

    prefixes = [
        prefix
        for length in range(num_tokens)
        for prefix, _ in Counter(s[:length] for s in samples).most_common(4)
    ]
    exact = SamplingParams(temperature=0, max_tokens=1, logprobs=VOCAB_SIZE)
    for prefix, result in zip(
        prefixes, generate(engine, [prompt + list(p) for p in prefixes], exact)
    ):
        logprobs = torch.full((VOCAB_SIZE,), -torch.inf, dtype=torch.float64)
        for token, logprob in result.outputs[0].logprobs[0].items():
            logprobs[token] = logprob.logprob
        probs = (logprobs / temperature).softmax(0)
        probs[probs < min_p * probs.max()] = 0
        assert min_p == 0 or (probs == 0).any()
        probs /= probs.sum()

        following = [s[len(prefix)] for s in samples if s[: len(prefix)] == prefix]
        counts = torch.bincount(torch.tensor(following), minlength=VOCAB_SIZE).double()
        assert counts[probs == 0].sum() == 0
        expected = probs * len(following)
        rare = expected < 5
        counts = torch.cat((counts[~rare], counts[rare].sum()[None]))
        expected = torch.cat((expected[~rare], expected[rare].sum()[None]))
        counts, expected = counts[expected > 0], expected[expected > 0]
        chi2 = ((counts - expected) ** 2 / expected).sum()
        dof = torch.tensor(len(counts) - 1.0)
        p_value = torch.special.gammaincc(dof / 2, chi2 / 2)
        assert p_value > 1e-4, (prefix, len(following), float(chi2), len(counts))


@pytest.mark.parametrize("temperature,min_p", [(1.0, 0.0), (1.0, 0.005), (0.6, 0.005)])
def test_sampled_output_follows_target_distribution(engine, temperature, min_p):
    (prompt,) = random_prompts([40], VOCAB_SIZE)
    assert_samples_follow_target(engine, prompt, temperature, min_p)
