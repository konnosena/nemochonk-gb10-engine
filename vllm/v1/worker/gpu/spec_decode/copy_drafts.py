# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Drafts copied from the request's own tokens.

When the last `copy_min_match` or more tokens of a request occurred before in it, or
`MIN_PROMPT_MATCH` in its prompt, the tokens that followed the longest (then latest)
earlier occurrence replace the drafter's tokens. Only the request's own prompt and
output are searched.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.spec_decode.copy_drafts import MIN_PROMPT_MATCH

# Longer matches are not told apart: the latest one wins.
MAX_MATCH = 32
_BLOCK = 1024


@triton.jit(do_not_specialize=["token_ids_stride"])
def _find_match_kernel(
    token_ids_ptr,  # [max_num_reqs, token_ids_stride]
    token_ids_stride: tl.int64,
    idx_mapping_ptr,  # [num_reqs]
    total_len_ptr,  # [max_num_reqs]
    prompt_len_ptr,  # [max_num_reqs]
    num_sampled_ptr,  # [num_reqs]
    best_ptr,  # [num_reqs] match length << 32 | end of the match, 0 without one
    MIN_MATCH: tl.constexpr,
    MIN_PROMPT_MATCH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(num_sampled_ptr + row) == 0:
        return
    slot = tl.load(idx_mapping_ptr + row).to(tl.int64)
    total_len = tl.load(total_len_ptr + slot).to(tl.int64)
    tokens = token_ids_ptr + slot * token_ids_stride
    ends = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK) + 1
    alive = ends < total_len
    length = tl.zeros([BLOCK], dtype=tl.int64)
    back = 1
    searching = tl.max(alive.to(tl.int32), axis=0)
    while searching > 0:
        alive = alive & (ends >= back)
        seen = tl.load(tokens + ends - back, mask=alive, other=0)
        alive = alive & (seen == tl.load(tokens + total_len - back))
        length += alive.to(tl.int64)
        searching = tl.where(back < MAX_MATCH, tl.max(alive.to(tl.int32), axis=0), 0)
        back += 1
    in_prompt = ends <= tl.load(prompt_len_ptr + slot)
    enough = length >= tl.where(in_prompt, MIN_PROMPT_MATCH, MIN_MATCH)
    best = tl.max(tl.where(enough, (length << 32) | ends, 0), axis=0)
    if best > 0:
        tl.atomic_max(best_ptr + row, best)


@triton.jit(do_not_specialize=["token_ids_stride"])
def _write_copies_kernel(
    token_ids_ptr,
    token_ids_stride: tl.int64,
    idx_mapping_ptr,
    total_len_ptr,
    best_ptr,
    draft_tokens_ptr,  # [num_reqs, NUM_COPIES]
    draft_tokens_stride,
    NUM_COPIES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    best = tl.load(best_ptr + row)
    if best == 0:
        return
    slot = tl.load(idx_mapping_ptr + row).to(tl.int64)
    total_len = tl.load(total_len_ptr + slot).to(tl.int64)
    end = best & 0xFFFFFFFF
    steps = tl.arange(0, BLOCK)
    # A match that overlaps the end repeats with this period.
    period = total_len - end
    copies = tl.load(token_ids_ptr + slot * token_ids_stride + end + steps % period)
    tl.store(
        draft_tokens_ptr + row * draft_tokens_stride + steps,
        copies.to(draft_tokens_ptr.dtype.element_ty),
        mask=steps < NUM_COPIES,
    )


class CopyDrafter:
    def __init__(
        self, max_num_reqs: int, num_copies: int, min_match: int, device: torch.device
    ):
        self.num_copies = num_copies
        self.min_match = min_match
        self.best = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)

    def overwrite_drafts(
        self,
        # [num_reqs, num_copies]
        draft_tokens: torch.Tensor,
        # [max_num_reqs, max_model_len]
        token_ids: torch.Tensor,
        # [max_num_reqs]
        total_len: torch.Tensor,
        # [max_num_reqs]
        prompt_len: torch.Tensor,
        # [num_reqs]
        idx_mapping: torch.Tensor,
        # [num_reqs]
        num_sampled: torch.Tensor,
        max_total_len: int,
    ) -> None:
        """Put copies in the rows of `draft_tokens` whose request has a match.

        `max_total_len` bounds the token count of every request in the batch.
        """
        num_reqs = draft_tokens.shape[0]
        best = self.best[:num_reqs].zero_()
        _find_match_kernel[(num_reqs, triton.cdiv(max_total_len, _BLOCK))](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            prompt_len,
            num_sampled,
            best,
            MIN_MATCH=self.min_match,
            MIN_PROMPT_MATCH=min(MIN_PROMPT_MATCH, self.min_match),
            MAX_MATCH=max(MAX_MATCH, self.min_match),
            BLOCK=_BLOCK,
        )
        _write_copies_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            best,
            draft_tokens,
            draft_tokens.stride(0),
            NUM_COPIES=self.num_copies,
            BLOCK=triton.next_power_of_2(self.num_copies),
        )
