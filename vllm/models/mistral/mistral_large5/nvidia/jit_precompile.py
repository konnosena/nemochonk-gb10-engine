# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""round 11: compile, before the JIT monitor starts, the ML5 Triton kernel variants that the first
real requests used to compile (VLLM_ML5_JIT_PRECOMPILE=1, default). kernel_warmup() calls precompile(worker) after the
KV cache exists; each kernel runs once on a few dummy rows against a layer's real cache tensors, so the argument
strides / alignments / integer specializations are the serving ones, and does no work (no valid top-k entry, no
checkpoint, outputs into scratch tensors):

- _sparse_mqa_fp8_final_kernel, unsplit default launch (>= 96 query rows): prefix-cache tails of >= 96 tokens over a
  long cached context take the FP8 kernel route (sparse_mqa.num_fp8_prefills); decode batches never reach this launch
  config, so the first such request compiled it mid-serving. Also the prefill-direct launch config.
- store_cache_checkpoints_kernel: GDP prefix-cache checkpoints (first prefill crossing a block boundary).
- BuildPrefillChunkMetadataKernel: alignment / multiple-of-16 variants of the indexer prefill metadata.
- _clamped_relu2_mx8_kernel (K 4096 / 12288) and _gated_rms_hq_kernel with a row count that is not a multiple of 16:
  the profile run only compiled the multiple-of-16 variants (max_num_batched_tokens rows).
"""

import os
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_ML5_JIT_PRECOMPILE", "1") == "1"


def _models(worker) -> list:
    out = []
    for get in ("get_model", "get_draft_model"):
        try:
            m = getattr(worker, get)()
        except Exception:  # noqa: BLE001 - no draft model
            m = None
        if m is not None:
            out.append(m)
    return out


def _sparse_mqa(models) -> bool:
    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as smqa
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import triton_sparse_mqa_fp8_fwd
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    for m in models:
        for mod in m.modules():
            impl = getattr(mod, "impl", None)
            kv = getattr(mod, "kv_cache", None)
            topk = getattr(mod, "topk_indices_buffer", None)
            if not (isinstance(impl, smqa.SparseMQAImpl) and impl.is_fp8 and isinstance(kv, torch.Tensor)
                    and kv.numel() and isinstance(topk, torch.Tensor)):
                continue
            rows, _ = flat_kv_row_view(kv[:, 0], kv.shape[2])
            n, dev = 128, kv.device
            q = torch.zeros(n, impl.num_heads, impl.head_size, dtype=torch.bfloat16, device=dev)
            idx = torch.zeros(n, 1, topk.shape[1], dtype=torch.int32, device=dev)
            valid = torch.zeros(n, dtype=torch.int32, device=dev)
            out = torch.empty_like(q)
            kvr = rows.unsqueeze(1)
            impl.kernel(q, kvr, idx, impl.scale, None, valid, out)
            triton_sparse_mqa_fp8_fwd(q, kvr, idx, impl.scale, None, valid, out,
                                      final_block_n=smqa._SMQA_PREFILL_BN, final_num_stages=smqa._SMQA_PREFILL_STAGES)
            return True
    return False


def _checkpoint_export(models) -> bool:
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata

    for mod in models[0].modules():
        ex = getattr(mod, "_checkpoint_exporter", None)
        kvc = getattr(mod, "kv_cache", None)
        if ex is None or not isinstance(kvc, (list, tuple)) or len(kvc) < 2:
            continue
        if not getattr(mod, "_exports_checkpoints", False) or not hasattr(mod, "_conv_state_and_weight"):
            continue
        conv_state, _ = mod._conv_state_and_weight()
        ssm = kvc[1]
        if not (isinstance(ssm, torch.Tensor) and ssm.numel() and conv_state.numel()):
            continue
        dev = ssm.device
        z = torch.zeros(1, dtype=torch.int32, device=dev)  # offset 0 / NULL state: no store
        ex.export(
            MambaPrefillCheckpointMetadata(z, z.clone()),
            raw_qkv=torch.zeros(16, conv_state.shape[1], dtype=conv_state.dtype, device=dev),
            conv_state=conv_state,
            cu_seqlens=torch.zeros(2, dtype=torch.int32, device=dev),
            recurrent_checkpoint=torch.zeros(1, *ssm.shape[1:], dtype=ssm.dtype, device=dev),
            recurrent_state=ssm,
        )
        return True
    return False


def _prefill_chunk_metadata() -> bool:
    """BuildPrefillChunkMetadataKernel (DSA indexer prefill metadata): its seq-lens pointer is 16-byte aligned or not
    and its query_slice_stop a multiple of 16 or not depending on the batch, four variants in all."""
    from vllm.v1.attention.backends.mla.indexer import BuildPrefillChunkMetadataKernel as B

    dev = torch.device("cuda", torch.cuda.current_device())
    i32 = dict(dtype=torch.int32, device=dev)
    qsl, cu = torch.tensor([0, 1], **i32), torch.tensor([0, 1], **i32)
    for off in (0, 1):
        lens = torch.ones(8, **i32)[off:]
        for stop in (16, 17):
            t2s, ks, ke = torch.zeros(32, **i32), torch.zeros(32, **i32), torch.zeros(32, **i32)
            B.kernel[(1,)](qsl, lens, cu, cu, None, t2s, ks, ke, 0, stop, 0, 1, 1,
                           BLOCK_SIZE=B.BLOCK_SIZE, COMPRESS_RATIO=1)
    return True


def _odd_rows() -> list[str]:
    done = []
    dev = torch.device("cuda", torch.cuda.current_device())
    from vllm.models.mistral.mistral_large5.nvidia import mlp as _mlp

    if os.environ.get("VLLM_ML5_RELU2_MX8", "0") == "1":
        for k in (4096, 12288):
            _mlp.clamped_relu2_mx8(torch.zeros(257, k, dtype=torch.bfloat16, device=dev), 1.0)
        done.append("relu2_mx8")
    from vllm.models.mistral.mistral_large5.nvidia import gated_hq as _ghq

    if getattr(_ghq, "GATED_HQ", False):
        x = torch.zeros(257, 1536, dtype=torch.bfloat16, device=dev)
        _ghq._gated_hq(x, torch.zeros_like(x), torch.ones(1536, dtype=torch.bfloat16, device=dev), 1e-6, 64, 256)
        done.append("gated_rms_hq")
    return done


def _sampler(models) -> bool:
    """round 12: min_p chunk maxima and the Gumbel kernel with the min_p threshold (sampler path, FP32 logits)."""
    from vllm.v1.worker.gpu.sample import min_p as _mp

    if not _mp.MINP_FUSE:
        return False
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    cfg = models[0].config
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    v = int(cfg.vocab_size)
    dev = torch.device("cuda", torch.cuda.current_device())
    logits = torch.zeros(2, v, dtype=torch.float32, device=dev)
    idx = torch.zeros(2, dtype=torch.int32, device=dev)
    minp = torch.full((4,), 0.05, dtype=torch.float32, device=dev)
    part = _mp.min_p_chunk_max(logits, idx, minp)
    if part is None:
        return False
    gumbel_sample(logits, idx, torch.ones(4, dtype=torch.float32, device=dev), torch.zeros(4, dtype=torch.int64,
                  device=dev), torch.zeros(2, dtype=torch.int64, device=dev), apply_temperature=False,
                  is_drafting=False, min_p=minp, min_p_part=part)
    return True


def _router_bf16() -> bool:
    """round 12: bf16 router weight (exactness check per layer, before capture) + its decode GEMV per row bucket."""
    from vllm.model_executor.layers.fused_moe.router import gate_linear as _gl

    if not _gl._ROUTER_BF16 or _gl.router_bf16_prepare() == 0:
        return False
    from vllm.models.mistral.mistral_large5.nvidia.small_gemv import router_gemv_bf16

    wb = next(layer._w_bf16 for layer in _gl._X3_REGISTRY if layer._w_bf16 is not None)
    for m in (1, 2, 3, 5, 9, 17, 32):
        if m <= _gl._ROUTER_BF16_MAX_M:
            router_gemv_bf16(torch.zeros(m, wb.shape[1], dtype=torch.bfloat16, device=wb.device), wb)
    return True


def precompile(worker) -> None:
    if not ENABLED:
        return
    models = _models(worker)
    if not models or not any("MistralLarge5" in type(m).__name__ or "mistral_large5" in type(m).__module__
                             for m in models):
        return
    t0 = time.perf_counter()
    done: list[str] = []
    for name, fn in (("sparse_mqa_fp8", lambda: _sparse_mqa(models)), ("ckpt_export", lambda: _checkpoint_export(models)),
                     ("prefill_chunk_md", _prefill_chunk_metadata), ("sampler_minp", lambda: _sampler(models)), ("router_bf16", _router_bf16)):
        try:
            if fn():
                done.append(name)
        except Exception as e:  # noqa: BLE001 - a warmup must not stop the engine
            logger.warning("VLLM_ML5_JIT_PRECOMPILE: %s skipped (%s: %s)", name, type(e).__name__, e)
    try:
        done += _odd_rows()
    except Exception as e:  # noqa: BLE001
        logger.warning("VLLM_ML5_JIT_PRECOMPILE: odd-row kernels skipped (%s: %s)", type(e).__name__, e)
    torch.cuda.synchronize()
    logger.info("VLLM_ML5_JIT_PRECOMPILE: %s in %.2f s", ", ".join(done) or "nothing", time.perf_counter() - t0)
