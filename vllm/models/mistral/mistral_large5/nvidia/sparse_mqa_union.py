# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Prefill sparse MQA for groups of 8 neighbouring queries (kernels: csrc_gb10/smqa).

VLLM_ML5_SMQA_UNION=1 (default off): prefill tokens of the FP8 cache path (VLLM_ML5_SMQA_PREFILL_FP8=1) load each cache
row once per group, whichever of its queries selected it, instead of once per query. The kernels read the request-relative
selections, so the step needs no global indices either. Steps with fewer prefill tokens than min_tokens() keep the
per-query kernel.
"""

import ctypes
import os

import torch

from vllm.models.mistral.mistral_large5.nvidia import trunk_fused
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import FP8_ROW_BYTES
from vllm.triton_utils import LOG2E

UNION = os.environ.get("VLLM_ML5_SMQA_UNION", "0") == "1"
_MIN_TOKENS = int(os.environ.get("VLLM_ML5_SMQA_UNION_MIN_TOKENS", "512"))
_HEADS, _HEAD_DIM = 16, 256
_LIB = None


def min_tokens() -> int:
    """Above the widest CUDA graph (trunk_fused.set_min_tokens): the kernels take the step's own tables."""
    return max(_MIN_TOKENS, trunk_fused.MIN_TOKENS)


def _lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "smqa", "_smqa_C.so"))
        vp, i, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        lib.smqa_scratch_bytes.argtypes, lib.smqa_scratch_bytes.restype = [i], ll
        lib.smqa_prefill.argtypes = [
            vp, ll, vp, ll, i, vp, vp, ll, i, i, vp, ll, ll, i, ctypes.c_float, vp, ll, ll, vp, i, i, vp]
        _LIB = lib
    return _LIB


def supports(query: torch.Tensor, rows: torch.Tensor) -> bool:
    return (
        UNION
        and query.shape[0] >= min_tokens()
        and query.shape[1:] == (_HEADS, _HEAD_DIM)
        and rows.stride(0) == FP8_ROW_BYTES
        and rows.data_ptr() % 16 == 0
        and not torch.cuda.is_current_stream_capturing()
    )


def prefill(
    query: torch.Tensor,  # [tokens, 16, 256] BF16
    rows: torch.Tensor,  # [cache rows, 528] uint8
    topk_indices: torch.Tensor,  # [tokens, topk] int32, positions in the request, -1 padded
    token_to_req: torch.Tensor,  # [tokens] int32
    block_table: torch.Tensor,  # [requests, blocks] int32
    page_size: int,
    block_stride_rows: int,
    scale: float,
    out: torch.Tensor,  # as query
    scratch: torch.Tensor,
    plan_only: bool = False,
) -> None:
    lib = _lib()
    groups = scratch.numel() * scratch.itemsize // lib.smqa_scratch_bytes(1)
    rc = lib.smqa_prefill(
        rows.data_ptr(), rows.shape[0], topk_indices.data_ptr(), topk_indices.stride(0), topk_indices.shape[1],
        token_to_req.data_ptr(), block_table.data_ptr(), block_table.stride(0), page_size, block_stride_rows,
        query.data_ptr(), query.stride(0), query.stride(1), query.shape[0], scale * LOG2E,
        out.data_ptr(), out.stride(0), out.stride(1), scratch.data_ptr(), groups, int(plan_only),
        torch.cuda.current_stream(query.device).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"smqa_prefill failed: {rc}")
