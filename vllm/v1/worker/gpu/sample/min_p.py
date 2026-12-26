# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified in 2026 by NemoChonk GB10 contributors for NVIDIA GB10 serving; see NOTICE.
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _min_p_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        max_val = tl.max(tl.maximum(logits, max_val))
    max_val = max_val.to(tl.float32)

    threshold = max_val + tl.log(min_p)
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        logits = tl.where(logits < threshold, float("-inf"), logits)
        tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


# VLLM_MINP_SPLIT=1 -> two kernels over (row, vocab chunk) programs: chunk maxima, then the row max
# from the chunk maxima and the threshold of each chunk. max is order-independent and the threshold is the same
# expression, so the result is bit-identical to _min_p_kernel; ~136 us -> a few us per decode step at 262144 vocab.
_MINP_SPLIT = __import__("os").environ.get("VLLM_MINP_SPLIT", "0") == "1"
_MINP_CHUNKS = 64


@triton.jit
def _min_p_chunk_max_kernel(logits_ptr, logits_stride, expanded_idx_mapping_ptr, min_p_ptr, part_ptr, vocab_size,
                            CHUNK, NCH: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    token_idx = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return
    max_val = float("-inf")
    start = c * CHUNK
    for i in range(0, CHUNK, BLOCK_SIZE):
        block = start + i + tl.arange(0, BLOCK_SIZE)
        mask = (block < vocab_size) & (block < start + CHUNK)
        logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask, other=float("-inf"))
        max_val = tl.max(tl.maximum(logits, max_val))
    tl.store(part_ptr + token_idx * NCH + c, max_val.to(tl.float32))


@triton.jit
def _min_p_chunk_apply_kernel(logits_ptr, logits_stride, expanded_idx_mapping_ptr, min_p_ptr, part_ptr, vocab_size,
                              CHUNK, NCH: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    token_idx = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return
    max_val = tl.max(tl.load(part_ptr + token_idx * NCH + tl.arange(0, NCH)))
    threshold = max_val + tl.log(min_p)
    start = c * CHUNK
    for i in range(0, CHUNK, BLOCK_SIZE):
        block = start + i + tl.arange(0, BLOCK_SIZE)
        mask = (block < vocab_size) & (block < start + CHUNK)
        logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask, other=float("-inf"))
        logits = tl.where(logits < threshold, float("-inf"), logits)
        tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


def apply_min_p(
    logits: torch.Tensor, expanded_idx_mapping: torch.Tensor, min_p: torch.Tensor
) -> None:
    num_tokens, vocab_size = logits.shape
    if _MINP_SPLIT and logits.dtype == torch.float32 and vocab_size >= 16384:
        nch = _MINP_CHUNKS
        chunk = triton.cdiv(triton.cdiv(vocab_size, nch), 1024) * 1024
        part = torch.empty((num_tokens, nch), dtype=torch.float32, device=logits.device)
        grid = (num_tokens, nch)
        _min_p_chunk_max_kernel[grid](logits, logits.stride(0), expanded_idx_mapping, min_p, part, vocab_size,
                                      chunk, NCH=nch, BLOCK_SIZE=1024)
        _min_p_chunk_apply_kernel[grid](logits, logits.stride(0), expanded_idx_mapping, min_p, part, vocab_size,
                                        chunk, NCH=nch, BLOCK_SIZE=1024)
        return
    BLOCK_SIZE = 1024
    _min_p_kernel[(num_tokens,)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        min_p,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )


# round 12: VLLM_ML5_MINP_FUSE=1 (default, with VLLM_MINP_SPLIT=1) -> Sampler.sample without
# processed logits to return computes only the chunk maxima here, and the Gumbel kernel applies the threshold of each
# row to the logits it loads (the same comparison on the same values as _min_p_chunk_apply_kernel, so the same
# tokens): no read-modify-write pass over the [rows, vocab] FP32 logits.
MINP_FUSE = _MINP_SPLIT and __import__("os").environ.get("VLLM_ML5_MINP_FUSE", "1") == "1"


def min_p_chunk_max(logits: torch.Tensor, expanded_idx_mapping: torch.Tensor, min_p: torch.Tensor):
    """Chunk maxima [rows, NCH] for the fused threshold, or None when the split path does not apply."""
    num_tokens, vocab_size = logits.shape
    if not (MINP_FUSE and logits.dtype == torch.float32 and vocab_size >= 16384 and logits.stride(1) == 1):
        return None
    nch = _MINP_CHUNKS
    chunk = triton.cdiv(triton.cdiv(vocab_size, nch), 1024) * 1024
    part = torch.empty((num_tokens, nch), dtype=torch.float32, device=logits.device)
    _min_p_chunk_max_kernel[(num_tokens, nch)](logits, logits.stride(0), expanded_idx_mapping, min_p, part, vocab_size,
                                               chunk, NCH=nch, BLOCK_SIZE=1024)
    return part
