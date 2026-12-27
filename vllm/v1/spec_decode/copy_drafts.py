# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""How many copied drafts each request verifies next (`copy_min_match`).

The worker copies the drafts from the tokens on the GPU, after this decision: the
scheduler sees one step less of the output, and only sizes the step."""

from collections import deque
from collections.abc import Iterable
from weakref import WeakKeyDictionary

import numpy as np

from vllm.v1.request import Request

MAX_COPY_REQS = 4
"""Requests per step that verify more drafts than they have state slots."""

MAX_COPY_BATCH = 12
"""Running and waiting requests up to which any of them does."""


MAX_SHARED_COPIES = 15
"""Copies per request in a step of several requests."""

MIN_PROMPT_MATCH = 8
"""Tokens that suffice for a match in the prompt."""

_MAX_PAUSE = 64


def copy_widths(num_copies: int, num_drafter_tokens: int) -> list[int]:
    """The numbers of copies that a step may verify, from the first try upwards."""
    widths = [7, 15, 31]
    return [w for w in widths if num_drafter_tokens < w < num_copies] + [num_copies]


def max_copy_tokens(num_copies: int, num_drafter_tokens: int) -> int:
    """Most tokens that a step with copies verifies."""
    num_others = MAX_COPY_BATCH - MAX_COPY_REQS
    return max(
        1 + num_copies,
        MAX_COPY_REQS * (1 + min(num_copies, MAX_SHARED_COPIES))
        + num_others * (1 + num_drafter_tokens),
    )


_MASK = (1 << 64) - 1
_BASE = 0x9E3779B97F4A7C15


def _hash_grams(tokens: list[int], n: int) -> np.ndarray:
    ids = np.array(tokens, dtype=np.uint64) + np.uint64(1)
    grams = np.zeros(max(len(tokens) - n + 1, 0), dtype=np.uint64)
    for i in range(n):
        grams *= np.uint64(_BASE)
        grams += ids[i : i + len(grams)]
    return grams


def _count(sorted_grams: np.ndarray, gram: int) -> int:
    first = np.searchsorted(sorted_grams, np.uint64(gram), side="left")
    return int(np.searchsorted(sorted_grams, np.uint64(gram), side="right") - first)


class _SeenGrams:
    """Hashes of the runs of `n` tokens in a request."""

    def __init__(self, n: int):
        self.n = n
        self.drop = pow(_BASE, n, 1 << 64)
        self.num_tokens = 0
        self.initial = np.empty(0, dtype=np.uint64)
        self.added: set[int] = set()
        self.last = 0
        self.repeated = False

    def last_is_repeated(self, tokens) -> bool:
        """Whether the last `n` tokens also end earlier in `tokens`, which only
        grows between calls."""
        num_tokens = len(tokens)
        if num_tokens < self.n:
            return False
        if self.num_tokens == 0:
            grams = _hash_grams(tokens.copy(), self.n)
            self.last = int(grams[-1])
            grams.sort()
            self.initial = grams
            self.num_tokens = num_tokens
            self.repeated = _count(grams, self.last) > 1
        for i in range(self.num_tokens, num_tokens):
            new, old = tokens[i] + 1, tokens[i - self.n] + 1
            self.last = (self.last * _BASE + new - old * self.drop) & _MASK
            seen = self.last in self.added
            self.repeated = seen or _count(self.initial, self.last) > 0
            self.added.add(self.last)
        self.num_tokens = num_tokens
        return self.repeated


class _Copying:
    """What is known of the copies of one request."""

    def __init__(self, request: Request, min_match: int):
        self.grams = _SeenGrams(min_match)
        prompt = request.all_token_ids[: request.num_prompt_tokens]
        self.min_prompt_match = min(MIN_PROMPT_MATCH, min_match)
        self.prompt = np.sort(_hash_grams(prompt, self.min_prompt_match))
        self.num_in_flight: deque[int] = deque()
        """Drafts of each step whose result is not known."""
        self.level = 0
        """Index in the planner's `widths` of the most copies to try."""
        self.pause = 0
        self.next_pause = 1

    def last_is_repeated(self, request: Request) -> bool:
        tokens = request.all_token_ids
        if self.grams.last_is_repeated(tokens):
            return True
        if len(tokens) < self.min_prompt_match:
            return False
        last = _hash_grams(tokens[-self.min_prompt_match :], self.min_prompt_match)
        # The prompt itself ends with its last tokens.
        return _count(self.prompt, last[0]) > (request.num_output_tokens == 0)


class CopyPlanner:
    def __init__(
        self,
        num_copies: int,
        num_drafter_tokens: int,
        min_match: int,
        state_block_sizes: list[int],
    ):
        self.widths = copy_widths(num_copies, num_drafter_tokens)
        self.num_drafter_tokens = num_drafter_tokens
        self.min_match = min_match
        self.state_block_sizes = state_block_sizes
        self.copying: WeakKeyDictionary[Request, _Copying] = WeakKeyDictionary()

    def widen(self, running: Iterable[Request], num_requests: int) -> None:
        """Give more draft slots to the requests that repeat themselves.
        `num_requests` counts all that the next step may run."""
        requests = [r for r in running if r.spec_token_ids]
        for request in requests:
            if len(request.spec_token_ids) > self.num_drafter_tokens:
                # Widened for a step that left it out.
                request.spec_token_ids = [-1] * self.num_drafter_tokens
        if num_requests > MAX_COPY_BATCH:
            return
        most = self.widths[-1] if num_requests == 1 else MAX_SHARED_COPIES
        num_wide = 0
        for request in requests:
            if num_wide == MAX_COPY_REQS:
                break
            width = self._choose_width(request, most)
            if width:
                request.spec_token_ids = [-1] * width
                num_wide += 1

    def _choose_width(self, request: Request, most: int) -> int:
        copying = self.copying.get(request)
        if copying is None or request.num_tokens < copying.grams.num_tokens:
            copying = self.copying[request] = _Copying(request, self.min_match)
        repeats = copying.last_is_repeated(request)
        if copying.pause > 0:
            copying.pause -= 1
            return 0
        if repeats:
            for width in reversed(self.widths[: copying.level + 1]):
                if width <= most and not self._may_cross_state_block(request, width):
                    return width
        return 0

    def start_step(self, request: Request, num_drafts: int) -> None:
        copying = self.copying.get(request)
        if copying is not None:
            copying.num_in_flight.append(num_drafts)

    def finish_step(self, request: Request, num_accepted: int) -> None:
        """Copy more after a copy that was right to its end, less after any other."""
        copying = self.copying.get(request)
        if copying is None:
            return
        in_flight = copying.num_in_flight
        num_steps = 1 + request.num_output_placeholder_steps
        # A preemption drops steps, and the first steps were not noted.
        while len(in_flight) > num_steps:
            in_flight.popleft()
        num_drafts = in_flight.popleft() if len(in_flight) == num_steps else 0
        if num_drafts <= self.num_drafter_tokens:
            return
        if num_accepted >= num_drafts:
            copying.level = min(copying.level + 1, len(self.widths) - 1)
            copying.next_pause = 1
        else:
            copying.level = 0
            if num_accepted == 0:
                copying.pause = copying.next_pause
                copying.next_pause = min(2 * copying.next_pause, _MAX_PAUSE)

    def _may_cross_state_block(self, request: Request, num_copies: int) -> bool:
        """Whether the state at a prefix-cache boundary may be among the rows. Only
        rows with a state slot of the request's own can be cached."""
        num_drafts_in_flight = (
            request.num_output_placeholders - request.num_output_placeholder_steps
        )
        most = request.num_computed_tokens + 1 + num_copies
        least = request.num_computed_tokens - num_drafts_in_flight
        return any(most // size != least // size for size in self.state_block_sizes)
