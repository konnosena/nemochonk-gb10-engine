# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Drafts copied from the request's own tokens, next to an MTP drafter, on a small
target whose scores depend on its recurrent state."""

import math
from types import SimpleNamespace

import pytest
import torch

from tests.gb10.test_dflash2 import (
    VOCAB_SIZE,
    assert_samples_follow_target,
    generate,
    launch,
    pytestmark,  # noqa: F401
    random_prompts,
    shutdown,
)
from tests.gb10.test_dflash2_rollback import (
    assert_same_scores,
    greedy,
    set_recurrent_weights,
)
from tests.gb10.tiny_nemochonk import write_target
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.mamba.overflow_states import (
    OverflowCommitter,
    OverflowStates,
)
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.request import Request
from vllm.v1.spec_decode.copy_drafts import (
    MAX_COPY_BATCH,
    MAX_COPY_REQS,
    CopyPlanner,
    assign_overflow_rows,
)
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar
from vllm.v1.worker.gpu.model_states import mamba_hybrid
from vllm.v1.worker.gpu.spec_decode.copy_drafts import CopyDrafter

NUM_COPIES = 7
MIN_MATCH = 12
MTP_DEPTH = 2
NUM_SLOTS = 1 + MTP_DEPTH
NUM_OVERFLOW_ROWS = NUM_COPIES - MTP_DEPTH
# Small states: inputs that the convolution of the next token needs, and two heads.
NUM_INPUTS = 3
CONV_SHAPE = (NUM_INPUTS + MTP_DEPTH, 96)
RECURRENT_SHAPE = (2, 16, 32)
MTP = {
    "mtp": {
        "n_layers": 1,
        "depth": 3,
        "target_activation_layers": "-1",
        "norm_strategy": "megatron",
        "is_moe": True,
        "nope": "nope",
        "shortcut_moe": True,
        "dsa": {
            "topk": 128,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": False,
            "sharing": None,
        },
    }
}


def edited_copy(text: list[int], num_edits: int) -> list[int]:
    """`text` with wrong tokens after ever longer runs of right ones."""
    out: list[int] = []
    for run in range(MIN_MATCH, MIN_MATCH + num_edits):
        out += text[len(out) :][:run]
        out.append((text[len(out)] + 1) % VOCAB_SIZE)
    return out


PROMPTS = random_prompts([450, 40, 1100, 2500, 300], VOCAB_SIZE)
# The last two repeat nothing.
OUTPUTS = [
    edited_copy(PROMPTS[0], 15),
    PROMPTS[1] * 3,
    edited_copy(PROMPTS[2], 15),
    *random_prompts([300, 250], VOCAB_SIZE),
]


@pytest.fixture(scope="module")
def target(tmp_path_factory) -> str:
    return write_target(tmp_path_factory.mktemp("copy") / "target", VOCAB_SIZE, MTP)


@pytest.fixture(scope="module")
def target_scores(target) -> list:
    llm = launch(target, None, enable_trace_replay=True)
    set_recurrent_weights(llm)
    scores = [replay(llm, [p], [o])[0] for p, o in zip(PROMPTS, OUTPUTS)]
    shutdown(llm)
    return scores


@pytest.fixture(scope="module")
def warmup_windows() -> list[tuple[int, int]]:
    """Token count and pool part of every window that the engine ran at start-up
    among windows longer than its state slots."""
    return []


@pytest.fixture(scope="module")
def engine(target_scores, target, warmup_windows):
    def assign(window_lens: list[int], num_slots: int) -> list[int]:
        parts = assign_overflow_rows(window_lens, num_slots)
        warmup_windows.extend(zip(window_lens, parts))
        return parts

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mamba_hybrid, "assign_overflow_rows", assign)
        llm = launch_with_copies(target)
    yield llm
    shutdown(llm)


def launch_with_copies(target: str) -> LLM:
    return launch(
        target,
        None,
        max_num_seqs=MAX_COPY_BATCH + 4,
        enable_prefix_caching=True,
        enable_trace_replay=True,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": NUM_COPIES,
            "num_speculative_tokens_per_batch_size": [
                [1, 1, MTP_DEPTH],
                [2, 6, 1],
                [7, 64, 0],
            ],
            "copy_min_match": MIN_MATCH,
        },
    )


@pytest.fixture
def recurrent_engine(engine):
    model = engine.llm_engine.model_executor.driver_worker.worker.get_model()
    dummy = {name: weight.clone() for name, weight in model.named_parameters()}
    set_recurrent_weights(engine)
    yield engine
    model.load_state_dict(dummy, strict=False)


def replay(llm: LLM, prompts: list[list[int]], outputs: list[list[int]]) -> list:
    """The target's scores while it is made to write `outputs`."""
    params = [
        SamplingParams(
            temperature=0,
            max_tokens=len(output),
            ignore_eos=True,
            detokenize=False,
            logprobs=VOCAB_SIZE,
            trace_decode_token_ids=output,
        )
        for output in outputs
    ]
    results = [r.outputs[0] for r in generate(llm, prompts, params)]
    assert [list(r.token_ids) for r in results] == outputs
    return [(r.token_ids, r.logprobs) for r in results]


def accepted_lengths(llm: LLM) -> list[int]:
    """How many verifications so far accepted at least 1, 2, ... drafts."""
    name = "vllm:spec_decode_num_accepted_tokens_per_pos"
    (lengths,) = (m.values for m in llm.get_metrics() if m.name == name)
    return lengths


@pytest.mark.parametrize("concurrent", [False, True])
def test_scores_match_target(recurrent_engine, target_scores, concurrent):
    """Every accepted length leaves the target's own state. Of the concurrent
    requests, only some have anything to copy."""
    engine = recurrent_engine
    engine.reset_prefix_cache()
    before = accepted_lengths(engine)
    if concurrent:
        scores = replay(engine, PROMPTS, OUTPUTS)
    else:
        scores = [replay(engine, [p], [o])[0] for p, o in zip(PROMPTS, OUTPUTS)]
    assert_same_scores(target_scores, scores)

    lengths = [b - a for a, b in zip(before, accepted_lengths(engine))] + [0]
    assert all(a > b for a, b in zip(lengths, lengths[1:])), lengths


class OnlyText(StructuredOutputGrammar):
    """Allows one text, token by token."""

    def __init__(self, text: list[int]):
        self.text = text
        self.position = 0

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        if self.validate_tokens(tokens) != tokens:
            return False
        self.position += len(tokens)
        return True

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        allowed = self.text[self.position :]
        same = [a == b for a, b in zip(tokens, allowed)] + [False]
        return tokens[: same.index(False)]

    def rollback(self, num_tokens: int) -> None:
        self.position -= num_tokens

    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None:
        allowed = torch.zeros(bitmask.shape[1] * 32, dtype=torch.bool)
        allowed[self.text[self.position : self.position + 1]] = True
        bits = allowed.view(-1, 32) * (1 << torch.arange(32))
        bitmask[batch_index] = bits.sum(dim=1).to(torch.int32)

    def is_terminated(self) -> bool:
        return self.position == len(self.text)

    def reset(self) -> None:
        self.position = 0


def test_copies_follow_a_grammar(engine, monkeypatch):
    """Chat requests of this model always carry one."""

    def grammar_init(self, request: Request) -> None:
        text = OUTPUTS[int(request.sampling_params.structured_outputs.grammar)]
        request.structured_output_request.grammar = OnlyText(text)

    # The small target has no tokenizer to compile a real grammar with.
    monkeypatch.setattr(SamplingParams, "_validate_structured_outputs", lambda *_: None)
    monkeypatch.setattr(StructuredOutputManager, "grammar_init", grammar_init)
    params = [
        SamplingParams(
            temperature=0,
            max_tokens=len(output),
            ignore_eos=True,
            detokenize=False,
            structured_outputs=StructuredOutputsParams(grammar=str(i)),
        )
        for i, output in enumerate(OUTPUTS)
    ]
    before = accepted_lengths(engine)
    results = generate(engine, PROMPTS, params)
    assert [list(r.outputs[0].token_ids) for r in results] == OUTPUTS
    assert accepted_lengths(engine)[NUM_COPIES - 1] > before[NUM_COPIES - 1]


def test_requests_hold_only_the_states_of_the_drafter(engine):
    """The width of a copy must not grow the state of every request."""
    model = engine.llm_engine.model_executor.driver_worker.worker.get_model()
    sized_for = model.get_mamba_state_shape_from_config(engine.llm_engine.vllm_config)
    layers = [m for m in model.modules() if isinstance(m, MistralGDPAttention)]
    assert {layer.get_state_shape() for layer in layers} == {sized_for}
    (conv_len, _), _ = sized_for
    assert conv_len == layers[0].conv_kernel_size - 1 + MTP_DEPTH


def test_warmup_accepts_any_number_of_drafts(engine, warmup_windows):
    """Every window past the state slots has a part of the pool to commit from."""
    parts = [part for num_tokens, part in warmup_windows if num_tokens > NUM_SLOTS]
    assert parts and min(parts) >= 0


def test_state_at_a_prefix_cache_boundary(recurrent_engine):
    """A request that starts from the state that verifying copies left in the prefix
    cache scores as one that computes it, whichever verified token is the last one
    before the boundary."""
    engine = recurrent_engine
    core = engine.llm_engine.engine_core.engine_core
    (boundary,) = set(core.scheduler.copy_planner.state_block_sizes)
    lengths = [boundary - 40 - i for i in range(1 + NUM_COPIES)]
    prompts = random_prompts(lengths, VOCAB_SIZE)
    longer = [(prompt * 2)[: boundary + 20] for prompt in prompts]
    engine.reset_prefix_cache()
    for prompt, text in zip(prompts, longer):
        replay(engine, [prompt], [text[len(prompt) :]])

    one_token = SamplingParams(max_tokens=1, detokenize=False)
    cached = [generate(engine, [text], one_token)[0] for text in longer]
    assert [r.num_cached_tokens for r in cached] == [boundary] * len(longer)
    from_cache = [greedy(engine, [text])[0] for text in longer]
    engine.reset_prefix_cache()
    computed = [greedy(engine, [text])[0] for text in longer]
    assert_same_scores(computed, from_cache)


def test_sampled_output_follows_target_distribution(engine, monkeypatch):
    """With drafts that are fixed, so that their choice says nothing about the
    token that the target samples."""
    (prompt,) = random_prompts([40], VOCAB_SIZE)
    likely = torch.tensor(greedy(engine, [prompt])[0][0], device="cuda")

    def copy_likely_tokens(self, drafts, token_ids, total_len, idx_mapping, *_):
        for row, slot in enumerate(idx_mapping.tolist()):
            position = int(total_len[slot]) - len(prompt)
            drafts[row] = likely[position : position + NUM_COPIES]

    monkeypatch.setattr(CopyDrafter, "overwrite_drafts", copy_likely_tokens)
    monkeypatch.setattr(CopyPlanner, "_repeats_itself", lambda self, request: True)
    assert_samples_follow_target(engine, prompt, temperature=1.0, min_p=0.005)


def longest_match(tokens: list[int]) -> int:
    """End of the longest, then latest, earlier occurrence of the last tokens."""
    best = (0, 0)
    for end in range(1, len(tokens)):
        length = 0
        while length < min(32, end) and tokens[end - 1 - length] == tokens[-1 - length]:
            length += 1
        if length >= MIN_MATCH:
            best = max(best, (length, end))
    return best[1]


def repetitive_texts() -> list[list[int]]:
    random_text, two_tokens = random_prompts([1500, 1100], 5000)
    two_tokens = [t % 2 for t in two_tokens]
    return [
        random_text,
        [5, 6, 7],
        [7, 8, 9] * 20,
        two_tokens,
        random_text + random_text[100 : 100 + MIN_MATCH],
        random_text + random_text[100 : 99 + MIN_MATCH],
        random_text[:40] + [1] + random_text + random_text[5:40],
    ]


def test_copies_follow_the_longest_match():
    texts = repetitive_texts()
    size = len(texts)
    token_ids = torch.zeros(size, 2048, dtype=torch.int32, device="cuda")
    for row, text in enumerate(texts):
        token_ids[row, : len(text)] = torch.tensor(text)
    order = torch.randperm(size, generator=torch.Generator().manual_seed(0))
    drafts = torch.full((size, NUM_COPIES), -1, device="cuda")
    CopyDrafter(size, NUM_COPIES, MIN_MATCH, drafts.device).overwrite_drafts(
        drafts,
        token_ids,
        torch.tensor([len(text) for text in texts], device="cuda", dtype=torch.int32),
        order.cuda(),
        torch.ones(size, dtype=torch.int32, device="cuda"),
        max(map(len, texts)),
    )
    for row, text in enumerate(texts[i] for i in order):
        copies, end = list(text), longest_match(text)
        while len(copies) < len(text) + NUM_COPIES:
            copies.append(copies[end + len(copies) - len(text)] if end else -1)
        assert drafts[row].tolist() == copies[len(text) :]


def random_states(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator("cuda").manual_seed(len(shape))
    return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)


def make_overflow_states() -> OverflowStates:
    states = OverflowStates(
        NUM_OVERFLOW_ROWS,
        CONV_SHAPE,
        RECURRENT_SHAPE,
        (torch.bfloat16, torch.float32),
        torch.device("cuda"),
    )
    states.conv.copy_(random_states(states.conv.shape, torch.bfloat16))
    states.recurrent.copy_(random_states(states.recurrent.shape, torch.float32))
    return states


@pytest.mark.parametrize("accepted", [(4, 5, 6, 7), (8, 1, 8, 3)])
def test_commit_moves_only_the_accepted_states(accepted):
    """Two layers of different cache groups. The rows are four wide windows, one that
    verifies nothing and one that fits in its slots."""
    layers = [SimpleNamespace(overflow_states=make_overflow_states()) for _ in "ab"]
    num_sampled = [accepted[0], 0, *accepted[1:], 2]
    conv_rows, parts = [1, 0, 2, 3, 4, 5], [0, -1, 1, 2, 3, -1]
    conv_size = math.prod(CONV_SHAPE) * 2
    recurrent_size = math.prod(RECURRENT_SHAPE) * 4
    # [slots, layers, bytes], as a block of the cache holds the states of all layers.
    num_cache_slots = 2 * len(parts) * NUM_SLOTS + 1
    cache = torch.randint(
        256,
        (num_cache_slots, len(layers), conv_size + recurrent_size),
        dtype=torch.uint8,
        device="cuda",
    )
    slots = torch.randperm(num_cache_slots - 1).int().cuda() + 1
    slots = slots.view(2, len(parts), NUM_SLOTS)

    expected = cache.clone()
    for layer, states in enumerate(layer.overflow_states for layer in layers):
        conv = states.conv.view(torch.uint8).flatten(2)
        recurrent = states.recurrent.view(torch.uint8).flatten(1)
        for row, conv_row in enumerate(conv_rows):
            if conv_row == 0:
                continue
            shift = max(num_sampled[row] - NUM_SLOTS, 0)
            inputs = conv[conv_row, shift : shift + CONV_SHAPE[0]].flatten()
            expected[slots[layer, row, 0], layer, :conv_size] = inputs
            if shift > 0:
                state = recurrent[parts[row] * NUM_OVERFLOW_ROWS + shift - 1]
                expected[slots[layer, row, -1], layer, conv_size:] = state

    def per_state(values: list[int], dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device="cuda")

    first, stride = cache.data_ptr(), cache.stride(1)
    addrs = [first + i * stride + offset for i in (0, 1) for offset in (0, conv_size)]
    ctx = SimpleNamespace(
        num_states=4,
        aligned_state_indices=slots,
        state_base_addrs=per_state(addrs, torch.int64),
        state_block_strides=per_state([cache.stride(0)] * 4, torch.int64),
        state_elem_sizes=per_state([2, 4] * 2, torch.int32),
        state_inner_sizes=per_state(
            [CONV_SHAPE[1], math.prod(RECURRENT_SHAPE)] * 2, torch.int64
        ),
        state_conv_widths=per_state([CONV_SHAPE[0], 0] * 2, torch.int32),
        state_group_indices=per_state([0, 0, 1, 1], torch.int32),
    )
    in_slots = OverflowCommitter(ctx, layers, NUM_SLOTS, NUM_OVERFLOW_ROWS).commit(
        *(per_state(v, torch.int32) for v in (conv_rows, parts, num_sampled))
    )
    assert in_slots.tolist() == [min(n, NUM_SLOTS) for n in num_sampled]
    assert torch.equal(cache, expected)


def test_windows_start_with_the_accepted_inputs():
    states = make_overflow_states()
    conv_state = random_states((20, *CONV_SHAPE), torch.bfloat16)
    slots, accepted = [7, 19, 0, 4], [1, 3, 1, 2]
    expected = states.conv.clone()
    for row, (slot, num_accepted) in enumerate(zip(slots, accepted)):
        if slot > 0:  # 0 pads the batch
            inputs = conv_state[slot, num_accepted - 1 :][:NUM_INPUTS]
            expected[1 + row, :NUM_INPUTS] = inputs
    states.load_history(
        conv_state,
        torch.tensor(slots, dtype=torch.int32, device="cuda"),
        torch.tensor(accepted, dtype=torch.int32, device="cuda"),
        NUM_INPUTS,
    )
    assert torch.equal(states.conv, expected)


def make_planner() -> CopyPlanner:
    return CopyPlanner(NUM_COPIES, MTP_DEPTH, MIN_MATCH, state_block_sizes=[])


@pytest.mark.parametrize("num_prompt_tokens", [1, 40])
def test_scheduler_finds_the_same_matches(num_prompt_tokens):
    for text in repetitive_texts():
        planner = make_planner()
        request = Request("0", text[:num_prompt_tokens], SamplingParams(), None)
        for i in range(num_prompt_tokens, min(len(text), 200)):
            assert planner._repeats_itself(request) == (longest_match(text[:i]) > 0)
            request.append_output_token_ids(text[i])


def test_steps_stay_within_the_overflow_states():
    """Also when a step leaves out requests that were to verify copies in it."""
    planner = make_planner()
    text = [7, 8, 9] * 20
    running = [Request(str(i), text, SamplingParams(), None) for i in range(6)]
    for request in running:
        request.spec_token_ids = [-1]

    def num_wide() -> int:
        return sum(len(r.spec_token_ids) == NUM_COPIES for r in running)

    planner.widen(running, len(running))
    assert num_wide() == MAX_COPY_REQS
    running.reverse()
    planner.widen(running, len(running))
    assert num_wide() == MAX_COPY_REQS
    planner.widen(running, MAX_COPY_BATCH + 1)
    assert num_wide() == 0
