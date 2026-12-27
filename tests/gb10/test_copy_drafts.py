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
from vllm.model_executor.layers.mamba import overflow_states
from vllm.model_executor.layers.mamba.overflow_states import (
    OverflowCommitter,
    OverflowStates,
)
from vllm.model_executor.layers.mamba.replayed_states import ReplayedStateCopies
from vllm.models.mistral.mistral_large5.nvidia import gdp_dec_fused
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.gdp_dec_fused import gdp_decode_fused
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.request import Request
from vllm.v1.spec_decode.copy_drafts import (
    MAX_COPY_BATCH,
    MAX_COPY_REQS,
    MAX_SHARED_COPIES,
    MIN_PROMPT_MATCH,
    CopyPlanner,
    _Copying,
)
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar
from vllm.v1.worker.gpu.spec_decode.copy_drafts import CopyDrafter

NUM_COPIES = 31
MIN_MATCH = 12
MTP_DEPTH = 2
NUM_SLOTS = 1 + MTP_DEPTH
# Small states: inputs that the convolution of the next token needs, and two heads.
NUM_INPUTS = 3
NUM_HOUSEHOLDER = 3
RECURRENT_SHAPE = (NUM_HEADS, V_DIM, K_DIM) = (2, 64, 32)
CONV_DIM = NUM_HEADS * (K_DIM + NUM_HOUSEHOLDER * (K_DIM + V_DIM))
CONV_SHAPE = (NUM_INPUTS + MTP_DEPTH, CONV_DIM)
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
    for run in range(MIN_MATCH + 28, MIN_MATCH + 28 + num_edits):
        out += text[len(out) :][:run]
        out.append((text[len(out)] + 1) % VOCAB_SIZE)
    return out


PROMPTS = random_prompts([2000, 40, 1100, 2500, 300], VOCAB_SIZE)
# The last two repeat nothing.
OUTPUTS = [
    edited_copy(PROMPTS[0], 34),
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
def engine(target_scores, target):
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
    """Copies of all widths, most of their accepted lengths among them, leave the
    target's own state. Of the concurrent requests, only some have anything to copy."""
    engine = recurrent_engine
    engine.reset_prefix_cache()
    before = accepted_lengths(engine)
    if concurrent:
        scores = replay(engine, PROMPTS, OUTPUTS)
    else:
        scores = [replay(engine, [p], [o])[0] for p, o in zip(PROMPTS, OUTPUTS)]
    assert_same_scores(target_scores, scores)

    lengths = [b - a for a, b in zip(before, accepted_lengths(engine))]
    lengths = lengths[: MAX_SHARED_COPIES if concurrent else NUM_COPIES]
    assert lengths[-1] > 0 and len(set(lengths)) > 0.75 * len(lengths), str(lengths)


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
    last = MAX_SHARED_COPIES - 1
    assert accepted_lengths(engine)[last] > before[last]


def test_requests_hold_only_the_states_of_the_drafter(engine):
    """The width of a copy must not grow the state of every request."""
    model = engine.llm_engine.model_executor.driver_worker.worker.get_model()
    sized_for = model.get_mamba_state_shape_from_config(engine.llm_engine.vllm_config)
    layers = [m for m in model.modules() if isinstance(m, MistralGDPAttention)]
    assert {layer.get_state_shape() for layer in layers} == {sized_for}
    (conv_len, _), _ = sized_for
    assert conv_len == layers[0].conv_kernel_size - 1 + MTP_DEPTH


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

    def copy_likely_tokens(self, drafts, _, total_len, __, idx_mapping, *___):
        for row, slot in enumerate(idx_mapping.tolist()):
            position = int(total_len[slot]) - len(prompt)
            drafts[row] = likely[position : position + NUM_COPIES]

    monkeypatch.setattr(CopyDrafter, "overwrite_drafts", copy_likely_tokens)
    monkeypatch.setattr(_Copying, "last_is_repeated", lambda self, request: True)
    assert_samples_follow_target(engine, prompt, temperature=1.0, min_p=0.005)


def longest_match(tokens: list[int], num_prompt_tokens: int) -> int:
    """End of the longest, then latest, earlier occurrence of the last tokens."""
    best = (0, 0)
    for end in range(1, len(tokens)):
        length = 0
        while length < min(32, end) and tokens[end - 1 - length] == tokens[-1 - length]:
            length += 1
        if length >= (MIN_PROMPT_MATCH if end <= num_prompt_tokens else MIN_MATCH):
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
        random_text + random_text[100 : 100 + MIN_PROMPT_MATCH],
        random_text + random_text[100 : 99 + MIN_PROMPT_MATCH],
        random_text[:40] + [1] + random_text + random_text[5:40],
    ]


def test_copies_follow_the_longest_match():
    texts = repetitive_texts()
    size = len(texts)
    token_ids = torch.zeros(size, 2048, dtype=torch.int32, device="cuda")
    for row, text in enumerate(texts):
        token_ids[row, : len(text)] = torch.tensor(text)
    prompt_len = [len(text) // (1 + row % 2) for row, text in enumerate(texts)]
    order = torch.randperm(size, generator=torch.Generator().manual_seed(0))
    drafts = torch.full((size, NUM_COPIES), -1, device="cuda")
    CopyDrafter(size, NUM_COPIES, MIN_MATCH, drafts.device).overwrite_drafts(
        drafts,
        token_ids,
        torch.tensor([len(text) for text in texts], device="cuda", dtype=torch.int32),
        torch.tensor(prompt_len, device="cuda", dtype=torch.int32),
        order.cuda(),
        torch.ones(size, dtype=torch.int32, device="cuda"),
        max(map(len, texts)),
    )
    for row, i in enumerate(order.tolist()):
        text = texts[i]
        copies, end = list(text), longest_match(text, prompt_len[i])
        while len(copies) < len(text) + NUM_COPIES:
            copies.append(copies[end + len(copies) - len(text)] if end else -1)
        assert drafts[row].tolist() == copies[len(text) :]


def random_states(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator("cuda").manual_seed(len(shape))
    return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)


def make_overflow_states() -> OverflowStates:
    states = OverflowStates(
        NUM_COPIES,
        NUM_SLOTS,
        CONV_SHAPE,
        RECURRENT_SHAPE,
        NUM_HOUSEHOLDER,
        (torch.bfloat16, torch.float32),
        torch.device("cuda"),
    )
    states.conv.copy_(random_states(states.conv.shape, torch.bfloat16))
    states.qkv.copy_(random_states(states.qkv.shape, torch.bfloat16))
    return states


def on_gpu(values, dtype: torch.dtype = torch.int32) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, device="cuda")


def decode(states, cache, slots, window_lens, gates) -> None:
    """Run windows that start from the states in their first slots."""
    num_tokens = sum(window_lens)
    generator = torch.Generator("cuda").manual_seed(1)
    logits = torch.randn(
        num_tokens, NUM_HEADS, 1 + NUM_HOUSEHOLDER, device="cuda", generator=generator
    )
    gdp_decode_fused(
        states.qkv[:num_tokens],
        logits[..., 0].contiguous(),
        logits[..., 1:].contiguous(),
        torch.zeros(NUM_HEADS, device="cuda"),
        torch.zeros(NUM_HEADS, device="cuda"),
        None,
        cache,
        slots,
        on_gpu([0, *window_lens]).cumsum(0, dtype=torch.int32),
        on_gpu([1] * len(window_lens)),
        torch.empty(num_tokens, NUM_HEADS, V_DIM, dtype=torch.bfloat16, device="cuda"),
        NUM_HEADS,
        K_DIM,
        V_DIM,
        NUM_HOUSEHOLDER,
        gates,
    )


@pytest.mark.parametrize(
    "window_lens,accepted",
    [
        ((16, 16, 0, 9, 4, 2), (4, 16, 0, 7, 3, 2)),
        ((16, 1, 16, 0, 16, 16), (1, 1, 5, 0, 15, 8)),
        ((32,), (17,)),
        ((32,), (32,)),
    ],
)
@pytest.mark.parametrize("replay", [False, True])
def test_commit_leaves_the_state_of_the_last_accepted_token(
    window_lens, accepted, replay, monkeypatch
):
    """The state that the token stores when it has a slot, but for the rounding of
    float32. Two layers of different cache groups; a window of 0 tokens is a row that
    verifies nothing."""
    layers = [
        SimpleNamespace(
            overflow_states=make_overflow_states(),
            num_householder=NUM_HOUSEHOLDER,
            get_state_shape=lambda: (CONV_SHAPE, RECURRENT_SHAPE),
        )
        for _ in "ab"
    ]
    num_rows, max_window = len(window_lens), max(window_lens)
    rows = [row for row, n in enumerate(window_lens) if n > 0]
    windows = [rows.index(row) + 1 if row in rows else 0 for row in range(num_rows)]
    conv_size = math.prod(CONV_SHAPE) * 2
    recurrent_size = math.prod(RECURRENT_SHAPE) * 4
    # [slots, layers, bytes], as a block of the cache holds the states of all layers.
    num_cache_slots = 2 * num_rows * NUM_SLOTS + 2
    cache = random_states(
        (num_cache_slots, len(layers), (conv_size + recurrent_size) // 4), torch.float32
    )
    slots = (torch.randperm(num_cache_slots - 1).int().cuda() + 1)[:-1]
    slots = slots.view(2, num_rows, NUM_SLOTS)

    expected = []
    for layer, states in enumerate(layer.overflow_states for layer in layers):
        recurrent = cache[:, layer, conv_size // 4 :].unflatten(1, RECURRENT_SHAPE)
        every = torch.zeros(1 + len(rows) * max_window, *RECURRENT_SHAPE, device="cuda")
        every_slots = 1 + torch.arange(len(every) - 1, device="cuda", dtype=torch.int32)
        every_slots = every_slots.view(-1, max_window)
        every[every_slots[:, 0]] = recurrent[slots[layer, rows, 0]]
        lens = [window_lens[row] for row in rows]
        monkeypatch.setattr(gdp_dec_fused, "REPLAY", False)
        decode(states, every, every_slots, lens, None)
        monkeypatch.setattr(gdp_dec_fused, "REPLAY", replay)
        monkeypatch.setattr(overflow_states, "REPLAY", replay)
        decode(states, recurrent, slots[layer, rows], lens, states.gates)
        for window, row in enumerate(rows):
            shift = max(accepted[row] - NUM_SLOTS, 0)
            inputs = states.conv_windows(max_window)[1 + window, shift:]
            state = every[every_slots[window, accepted[row] - 1]]
            expected.append((layer, row, inputs[: CONV_SHAPE[0]].clone(), state))

    first, stride = cache.data_ptr(), cache.stride(1) * 4
    addrs = [first + i * stride + offset for i in (0, 1) for offset in (0, conv_size)]
    ctx = SimpleNamespace(
        num_states=4,
        aligned_state_indices=slots,
        state_base_addrs=on_gpu(addrs, torch.int64),
        state_block_strides=on_gpu([cache.stride(0) * 4] * 4, torch.int64),
        state_elem_sizes=on_gpu([2, 4] * 2),
        state_inner_sizes=on_gpu([CONV_DIM, math.prod(RECURRENT_SHAPE)] * 2, torch.int64),
        state_conv_widths=on_gpu([CONV_SHAPE[0], 0] * 2),
        state_group_indices=on_gpu([0, 0, 1, 1]),
        block_table_ptrs=on_gpu([group.data_ptr() for group in slots], torch.int64),
        block_table_stride_req=slots.stride(1),
    )
    first_tokens = [sum(window_lens[:row]) for row in range(num_rows)]
    in_slots = OverflowCommitter(ctx, layers, NUM_SLOTS).commit(
        on_gpu(windows), on_gpu(first_tokens), on_gpu(accepted), max_window
    )
    assert in_slots.tolist() == [min(n, NUM_SLOTS) for n in accepted]
    last_slots = in_slots - 1
    if replay:
        last_slots = torch.full_like(in_slots, NUM_SLOTS - 1)
        copy_states = ReplayedStateCopies(layers)
        rows = on_gpu(range(num_rows))
        copy_states(ctx, rows, 0 * rows, in_slots - 1, dst_col=last_slots)
    for layer, row, inputs, state in expected:
        conv = cache[slots[layer, row, 0], layer, : conv_size // 4]
        assert torch.equal(conv.view(torch.bfloat16), inputs.flatten())
        slot = slots[layer, row, last_slots[row]]
        committed = cache[slot, layer, conv_size // 4 :]
        torch.testing.assert_close(committed, state.flatten(), rtol=0, atol=1e-6)


@pytest.mark.parametrize("max_window", [16, 32])
def test_windows_start_with_the_accepted_inputs(max_window):
    states = make_overflow_states()
    conv_state = random_states((20, *CONV_SHAPE), torch.bfloat16)
    slots, accepted = ([7, 19, 0, 4], [1, 3, 1, 2]) if max_window == 16 else ([7], [2])
    expected = states.conv_windows(max_window).clone()
    for row, (slot, num_accepted) in enumerate(zip(slots, accepted)):
        if slot > 0:  # 0 pads the batch
            inputs = conv_state[slot, num_accepted - 1 :][:NUM_INPUTS]
            expected[1 + row, :NUM_INPUTS] = inputs
    windows = states.load_history(
        conv_state, on_gpu(slots), on_gpu(accepted), max_window
    )
    assert torch.equal(windows, expected)


def make_planner() -> CopyPlanner:
    return CopyPlanner(NUM_COPIES, MTP_DEPTH, MIN_MATCH, state_block_sizes=[])


@pytest.mark.parametrize("num_prompt_tokens", [1, 40])
def test_scheduler_finds_the_same_matches(num_prompt_tokens):
    for text in repetitive_texts():
        planner = make_planner()
        request = Request("0", text[:num_prompt_tokens], SamplingParams(), None)
        for i in range(num_prompt_tokens, min(len(text), 200)):
            copying = planner.copying.setdefault(request, _Copying(request, MIN_MATCH))
            match = longest_match(text[:i], num_prompt_tokens)
            for _ in "ab":  # Not every step brings a token.
                assert copying.last_is_repeated(request) == (match > 0)
            request.append_output_token_ids(text[i])


def test_steps_stay_within_the_overflow_states():
    """Also when a step leaves out requests that were to verify copies in it."""
    planner = make_planner()
    text = [7, 8, 9] * 20
    running = [Request(str(i), text, SamplingParams(), None) for i in range(6)]
    for request in running:
        request.spec_token_ids = [-1]

    def num_wide() -> int:
        return sum(len(r.spec_token_ids) > MTP_DEPTH for r in running)

    planner.widen(running, len(running))
    assert num_wide() == MAX_COPY_REQS
    running.reverse()
    planner.widen(running, len(running))
    assert num_wide() == MAX_COPY_REQS
    planner.widen(running, MAX_COPY_BATCH + 1)
    assert num_wide() == 0


@pytest.mark.parametrize("num_requests", [1, 2])
def test_copies_grow_while_they_are_right(num_requests):
    planner = make_planner()
    request = Request("0", [7, 8, 9] * 20, SamplingParams(), None)

    def step(num_accepted: int | None) -> int:
        """Copies in a step of which all or `num_accepted` are right."""
        request.spec_token_ids = [-1]
        planner.widen([request], num_requests)
        width = len(request.spec_token_ids)
        planner.start_step(request, width)
        planner.finish_step(request, width if num_accepted is None else num_accepted)
        return width

    grown = [7, 15, 31, 31] if num_requests == 1 else [7, 15, 15, 15]
    assert [step(None) for _ in grown] == grown
    assert [step(2), step(0), step(1)] == [grown[-1], 7, 1]
    # A copy wrong from its first token pauses copying, ever longer.
    assert [step(0) for _ in range(9)] == [7, 1, 1, 7, 1, 1, 1, 1, 7]
