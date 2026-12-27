# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Which requests verify a long copied draft next (`copy_min_match`).

The worker copies the drafts from the tokens on the GPU, after this decision: the
scheduler sees one step less of the output, and only sizes the step."""

from collections.abc import Iterable
from weakref import WeakKeyDictionary

import numpy as np

from vllm.v1.request import Request

MAX_COPY_REQS = 4
"""Requests per step that verify more drafts than they have state slots."""

MAX_COPY_BATCH = 12
"""Running and waiting requests up to which any of them does."""


def assign_overflow_rows(window_lens: list[int], num_slots: int) -> list[int]:
    """The part of `OverflowStates.recurrent` for each window of a step, -1 for the
    windows that fit in the state slots."""
    parts, num_parts = [], 0
    for window_len in window_lens:
        overflows = window_len > num_slots and num_parts < MAX_COPY_REQS
        parts.append(num_parts if overflows else -1)
        num_parts += overflows
    return parts


_MASK = (1 << 64) - 1
_BASE = 0x9E3779B97F4A7C15


class _SeenGrams:
    """Hashes of the runs of `n` tokens in a request."""

    def __init__(self, n: int):
        self.n = n
        self.drop = pow(_BASE, n, 1 << 64)
        self.num_tokens = 0
        self.initial = np.empty(0, dtype=np.uint64)
        self.added: set[int] = set()
        self.last = 0

    def last_is_repeated(self, tokens) -> bool:
        """Whether the last `n` tokens also end earlier in `tokens`, which only
        grows between calls."""
        num_tokens = len(tokens)
        if num_tokens < self.n:
            return False
        if self.num_tokens == 0:
            ids = np.array(tokens.copy(), dtype=np.uint64) + np.uint64(1)
            grams = np.zeros(num_tokens - self.n + 1, dtype=np.uint64)
            for i in range(self.n):
                grams *= np.uint64(_BASE)
                grams += ids[i : i + len(grams)]
            self.last = int(grams[-1])
            grams.sort()
            self.initial = grams
            self.num_tokens = num_tokens
            return len(grams) > 1 and self._count_initial() > 1
        repeated = self.last in self.added
        for i in range(self.num_tokens, num_tokens):
            new, old = tokens[i] + 1, tokens[i - self.n] + 1
            self.last = (self.last * _BASE + new - old * self.drop) & _MASK
            repeated = self.last in self.added
            self.added.add(self.last)
        self.num_tokens = num_tokens
        return repeated or self._count_initial() > 0

    def _count_initial(self) -> int:
        gram = np.uint64(self.last)
        first = np.searchsorted(self.initial, gram, side="left")
        return int(np.searchsorted(self.initial, gram, side="right") - first)


class CopyPlanner:
    def __init__(
        self,
        num_copies: int,
        num_drafter_tokens: int,
        min_match: int,
        state_block_sizes: list[int],
    ):
        self.placeholders = [-1] * num_copies
        self.drafter_placeholders = [-1] * num_drafter_tokens
        self.min_match = min_match
        self.state_block_sizes = state_block_sizes
        self.grams: WeakKeyDictionary[Request, _SeenGrams] = WeakKeyDictionary()

    def widen(self, running: Iterable[Request], num_requests: int) -> None:
        """Give `num_copies` draft slots to the requests that repeat themselves.
        `num_requests` counts all that the next step may run."""
        requests = [r for r in running if r.spec_token_ids]
        for request in requests:
            if request.spec_token_ids is self.placeholders:
                # Widened for a step that left it out.
                request.spec_token_ids = self.drafter_placeholders
        if num_requests > MAX_COPY_BATCH:
            return
        num_wide = 0
        for request in requests:
            if (
                num_wide < MAX_COPY_REQS
                and not request.use_structured_output
                and not self._may_cross_state_block(request)
                and self._repeats_itself(request)
            ):
                request.spec_token_ids = self.placeholders
                num_wide += 1

    def _repeats_itself(self, request: Request) -> bool:
        grams = self.grams.get(request)
        if grams is None or request.num_tokens < grams.num_tokens:
            grams = self.grams[request] = _SeenGrams(self.min_match)
        return grams.last_is_repeated(request.all_token_ids)

    def _may_cross_state_block(self, request: Request) -> bool:
        """Whether the state at a prefix-cache boundary may be among the rows. Only
        rows with a state slot of the request's own can be cached."""
        num_drafts_in_flight = (
            request.num_output_placeholders - request.num_output_placeholder_steps
        )
        most = request.num_computed_tokens + 1 + len(self.placeholders)
        least = request.num_computed_tokens - num_drafts_in_flight
        return any(most // size != least // size for size in self.state_block_sizes)
