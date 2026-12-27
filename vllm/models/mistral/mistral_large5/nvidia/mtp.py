# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified in 2026 by NemoChonk GB10 contributors for NVIDIA GB10 serving; see NOTICE.
"""vLLM-native sequential MTP drafter (`MistralLarge5MTP`) for Mistral Large 5."""

import copy
from collections.abc import Iterable
from typing import ClassVar

import regex as re
import os

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import (
    exclude_ml5_draft_latent_projections_without_fp8_scales,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.model import (
    _map_ml5_layer_subname,
    prepare_ml5_weights,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.platforms import current_platform

_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
# 3-tap MTP overlay (VLLM_ML5_MTP_OVERLAY=<drafter .safetensors>): its tensors replace the
# checkpoint's mtp_* tensors of the same name; mtp_fc_3tap fuses the target taps into the first draft input:
# h_in = fc_3tap(cat(tap3, tap21, unitRMS(h_final))) + h_final
_MTP_OVERLAY = __import__("os").environ.get("VLLM_ML5_MTP_OVERLAY", "")
# round 11: VLLM_ML5_MTP_PROF=1 -> torch-profiler ranges (mtp.*) around the drafter parts
_MTP_PROF = __import__("os").environ.get("VLLM_ML5_MTP_PROF", "0") == "1"


# round 11: VLLM_ML5_MTP_PRUNE=1 (default) -> a drafter forward of at least
# VLLM_ML5_MTP_PRUNE_MIN_TOKENS rows (eager prefill steps only, not inside a CUDA graph) runs the K/V and indexer
# cache writes and the attention for every row, but the attention output projection, the FFN / MoE and the final norm
# only for the rows the speculator reads (each request's last token, MTPSpeculator.set_prefill_rows): no other row of
# the drafter output is read (the draft logits and the next draft step's hidden state come from those rows only).
_MTP_PRUNE = __import__("os").environ.get("VLLM_ML5_MTP_PRUNE", "1") == "1"
_MTP_PRUNE_MIN = int(__import__("os").environ.get("VLLM_ML5_MTP_PRUNE_MIN_TOKENS", "512"))


# round 11: VLLM_ML5_MTP_TWIN=1 -> fc_3tap also gets an MXFP8 twin (Humming W8A8) used for calls of
# >= VLLM_ML5_MTP_TWIN_MIN_TOKENS rows, with its input [tap3 | tap21 | unit_rms(h)] built by one kernel
# (mtp_fast.fc3_input); eagle_linear's twin comes from trunk_mx8 (target "mtp_in")
_MTP_TWIN = __import__("os").environ.get("VLLM_ML5_MTP_TWIN", "1") == "1"
_MTP_TWIN_MIN = int(__import__("os").environ.get("VLLM_ML5_MTP_TWIN_MIN_TOKENS", "1024"))
# VLLM_ML5_MTP_HQ=1 (default off): in those calls the kernels that build the inputs of fc_3tap and eagle_linear write the
# twins' MXFP8 input (mtp_fast.fc3_input_mx8, eagle_input_mx8) instead of bf16 rows
_MTP_HQ = __import__("os").environ.get("VLLM_ML5_MTP_HQ", "0") == "1"


# round 11: VLLM_ML5_MTP_QPRUNE=1 (default; with the row pruning above) -> the drafter attention of a
# pruned prefill step also scores and attends for the kept rows only: the K/V and indexer-K cache writes still cover
# every row, but the indexer query, its top-k (fused fidx kernel over the gathered keys, the same per-row key ranges
# as the full indexer) and the sparse attention run for each request's last row only. Steps with decode rows or DCP
# take the full path.
_MTP_QPRUNE = __import__("os").environ.get("VLLM_ML5_MTP_QPRUNE", "1") == "1"
# round 11: VLLM_ML5_MTP_SHORTCUT_PRE=1 (default) -> the shortcut (routed) MoE input is the shortcut
# norm of the pre-attention residual. vLLM's MTP layer (=0) aliases the residual that post_attention_layernorm's in-place
# fused add overwrites, so the routed experts read norm(x + attn); the overlay drafter was trained with the
# shortcut norm of the pre-attention residual (taken before the DSA step), which =1 reproduces.
# r11p3 A/B (c1, ja/en, temp 0 / 1, ~9k draft steps per arm): accept_len 1.779 (=0) -> 1.812 (=1).
_MTP_SC_PRE = __import__("os").environ.get("VLLM_ML5_MTP_SHORTCUT_PRE", "1") == "1"
_QPRUNE_LOGGED: list = []
from vllm.logger import init_logger as _init_logger  # noqa: E402

logger = _init_logger(__name__)


def _num_reqs_of(attn_layer_name: str) -> int | None:
    """Requests in this step: rows of the layer's attention block table (None if unknown)."""
    try:
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        if isinstance(md, dict):
            bt = getattr(md.get(attn_layer_name), "block_table", None)
            if bt is not None:
                return int(bt.shape[0])
    except Exception:  # noqa: BLE001 - no forward context: no pruning
        return None
    return None


def _rf(name: str):
    if _MTP_PROF:
        return torch.profiler.record_function(name)
    import contextlib

    return contextlib.nullcontext()


def map_ml5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `MistralLarge5MTP`."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_ml5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


class MistralLarge5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward(  # type: ignore[override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for ML5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError(
                "MistralLarge5MTP requires mtp.dsa with index_topk configured"
            )
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def _attn_rows(self, normed_attn: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """MistralSparseMQAAttention.forward with the output projection on `rows` only (the K/V and indexer
        cache writes and the attention itself still cover every row)."""
        from vllm.models.mistral.mistral_large5.nvidia.sp_residual import call_row_parallel

        a = self.self_attn
        qkv, _ = a.qkv_proj(normed_attn)
        query, key, value = qkv.split([a.q_size, a.kv_size, a.v_size], dim=-1)
        if a.indexer is not None:
            a.indexer(normed_attn)
        attn_output = a.attn(query, key, value)
        output, _ = call_row_parallel(a.o_proj, attn_output.index_select(0, rows))
        return output

    def _attn_rows_q(self, normed_attn: torch.Tensor, rows: torch.Tensor) -> torch.Tensor | None:
        """Q-pruned MistralSparseMQAAttention.forward (VLLM_ML5_MTP_QPRUNE): cache writes for every row, indexer
        top-k / sparse attention / o_proj for `rows` only. None if this step does not qualify."""
        a = self.self_attn
        ix = a.indexer
        if not _MTP_QPRUNE or ix is None or not ix.use_fused_fp8 or ix.n_heads > 4:
            return None
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers import sparse_attn_indexer as sai
        from vllm.model_executor.layers.attention.attention import get_attention_context
        from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import SparseMQAMetadata
        from vllm.utils.torch_utils import _encode_layer_name
        from vllm.v1.attention.backends.mla.sparse_utils import (
            flat_kv_row_view,
            triton_convert_req_index_to_global_index,
        )
        from vllm.v1.worker.workspace import current_workspace_manager

        mds = get_forward_context().attn_metadata
        if isinstance(mds, list):
            mds = mds[0]
        if not isinstance(mds, dict):
            return None
        imd = mds.get(ix.k_cache.prefix)
        attn = a.attn
        attn_md, layer, kv_cache, slot_map = get_attention_context(attn.layer_name)
        impl = layer.impl
        pf = getattr(imd, "prefill", None)
        if (
            not isinstance(attn_md, SparseMQAMetadata)
            or slot_map is None
            or attn.attn_backend.forward_includes_kv_cache_update
            or attn.kv_sharing_target_layer_name is not None
            or attn.query_quant is not None
            or not getattr(impl, "is_fp8", False)
            or getattr(impl, "dcp_world_size", 1) > 1
            or pf is None
            or imd.num_decodes != 0
            or not pf.chunks
            or pf.shardq_gather_indices is not None
        ):
            return None
        if any(
            ch.pcp_deinterleave_idx is not None
            or ch.local_cu_seq_lens is None
            or ch.local_total_seq_lens <= 0
            or ch.cu_seqlen_ks.dtype != torch.int32
            for ch in pf.chunks
        ):
            return None
        lib = sai._fidx_lib()
        if lib is None:
            return None
        if not _QPRUNE_LOGGED:
            _QPRUNE_LOGGED.append(1)
            logger.info("VLLM_ML5_MTP_QPRUNE: drafter prefill attention for the kept rows only")
        dev = normed_attn.device
        n = rows.shape[0]
        # K/V and indexer-K cache writes: every row
        qkv, _ = a.qkv_proj(normed_attn)
        query, key, value = qkv.split([a.q_size, a.kv_size, a.v_size], dim=-1)
        impl.do_kv_cache_update(
            layer,
            key.view(-1, attn.num_kv_heads, attn.head_size),
            value.view(-1, attn.num_kv_heads, attn.head_size_v),
            kv_cache,
            slot_map,
        )
        kw, _ = ix.wk_weights_proj(normed_attn)
        k, weights = kw.split([ix.head_dim, ix.n_heads], dim=-1)
        torch.ops.vllm.mistral_large5_indexer_k_norm_cache_write(
            k,
            ix.k_norm.weight,
            ix.k_norm.bias,
            float(ix.k_norm.eps),
            ix.k_cache.kv_cache,
            _encode_layer_name(ix.k_cache.prefix),
            ix.k_amax_floor,
        )
        # indexer query and top-k: kept rows (topk buffer rows [0, n))
        topk_buf = ix.topk_indices_buffer
        q, _ = ix.wq_b(ix.q_input_norm(normed_attn.index_select(0, rows)))
        q_fp8, wq = torch.ops.vllm.mistral_large5_indexer_q_quant_scale(
            q.view(-1, ix.n_heads, ix.head_dim),
            weights.index_select(0, rows),
            ix.n_heads_padded,
            ix.weights_scale,
            ix.q_amax_floor,
            topk_buf,
        )
        max_keys = max(ch.max_local_total_seq_lens for ch in pf.chunks)
        vals, scs = sai._gather_workspace_shapes(max_keys, ix.head_dim, current_platform.fp8_dtype(), False)
        k_quant_full, k_scale_full = current_workspace_manager().get_simultaneous(vals, scs)
        from vllm import _custom_ops as ops

        topk = ix.topk_tokens
        topk_out = topk_buf[:n, :topk]
        q4 = q_fp8[:, :4].contiguous()
        w4 = wq[:, :4].contiguous()
        st = torch.empty((n, lib.stw), dtype=torch.int32, device=dev)
        cand = torch.empty((n * lib.cap * 2,), dtype=torch.int32, device=dev)
        for i, ch in enumerate(pf.chunks):
            k_quant = k_quant_full[: ch.max_local_total_seq_lens]
            k_scale = k_scale_full[: ch.max_local_total_seq_lens]
            if not ch.skip_kv_gather:
                ops.cp_gather_indexer_k_quant_cache(
                    ix.k_cache.kv_cache, k_quant, k_scale, ch.block_table, ch.local_cu_seq_lens
                )
            # every chunk scores all kept rows, those of other chunks against no keys
            at = rows - ch.token_start
            inside = (at >= 0) & (at < ch.token_end - ch.token_start)
            at = at.clamp(0, ch.token_end - ch.token_start - 1)
            ks = ch.cu_seqlen_ks.index_select(0, at) * inside.int()
            ke = ch.cu_seqlen_ke.index_select(0, at) * inside.int()
            ksc = k_scale.view(torch.float32).squeeze(-1).contiguous()
            out_i = topk_out if i == 0 else torch.empty_like(topk_out, memory_format=torch.contiguous_format)
            err = lib.fidx_topk(
                q4.data_ptr(), w4.data_ptr(), k_quant.data_ptr(), ksc.data_ptr(), ks.data_ptr(), ke.data_ptr(),
                n, k_quant.shape[0], topk, out_i.data_ptr(), out_i.stride(0),
                st.data_ptr(), cand.data_ptr(), torch.cuda.current_stream().cuda_stream,
            )
            if err:
                raise RuntimeError(f"fidx_topk failed ({err})")
            if i:
                topk_out.copy_(torch.where(inside[:, None], out_i, topk_out))
        # sparse attention: kept rows
        page_size = kv_cache.shape[2]
        kv_rows, stride_rows = flat_kv_row_view(kv_cache[:, 0], page_size)
        gidx, valid = triton_convert_req_index_to_global_index(
            attn_md.token_to_req.index_select(0, rows),
            attn_md.block_table,
            topk_buf[:n],
            BLOCK_SIZE=page_size,
            BLOCK_STRIDE_ROWS=stride_rows,
            NUM_TOPK_TOKENS=topk_buf.shape[1],
            HAS_PREFILL_WORKSPACE=False,
            prefill_workspace_request_ids=None,
            prefill_workspace_starts=None,
            return_valid_counts=True,
        )
        qr = query.index_select(0, rows).view(n, attn.num_heads, attn.head_size)
        out = torch.empty((n, attn.num_heads, attn.head_size_v), dtype=query.dtype, device=dev)
        impl.kernel(qr, kv_rows.unsqueeze(1), gidx.unsqueeze(1), impl.scale, None, valid, out)
        from vllm.models.mistral.mistral_large5.nvidia.sp_residual import call_row_parallel

        output, _ = call_row_parallel(a.o_proj, out.view(n, -1))
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if rows is not None:
            return self._forward_rows(hidden_states, residual, rows)
        with _rf("mtp.attn_norm"):
            if residual is None:
                residual = hidden_states
                normed_attn = self.input_layernorm(hidden_states)
            else:
                normed_attn, residual = self.input_layernorm(hidden_states, residual)

        shortcut_in = residual if self.has_shortcut else None
        routed_pre = None
        if _MTP_SC_PRE and self.has_shortcut and isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_norm is not None
            routed_pre = self.mlp.shortcut_norm(residual)
        with _rf("mtp.attn"):
            attn_out = self.self_attn(normed_attn)
        with _rf("mtp.ffn_norm"):
            normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            with _rf("mtp.shortcut_norm"):
                if self.has_shortcut:
                    assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                    routed_in = routed_pre if routed_pre is not None else self.mlp.shortcut_norm(shortcut_in)
                else:
                    routed_in = normed_ffn
            with _rf("mtp.moe"):
                routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            with _rf("mtp.moe_add"):
                ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual

    def _forward_rows(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """forward() for the rows `rows` only (outputs [len(rows), hidden]): the same ops, and the same aliasing
        of the shortcut input with the residual as forward(), on the selected rows."""
        with _rf("mtp.attn_norm"):
            if residual is None:
                residual = hidden_states
                normed_attn = self.input_layernorm(hidden_states)
            else:
                normed_attn, residual = self.input_layernorm(hidden_states, residual)
        with _rf("mtp.attn"):
            attn_out = self._attn_rows_q(normed_attn, rows)
            if attn_out is None:
                attn_out = self._attn_rows(normed_attn, rows)
        residual = residual.index_select(0, rows)
        shortcut_in = residual if self.has_shortcut else None
        routed_pre = None
        if _MTP_SC_PRE and self.has_shortcut and isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_norm is not None
            routed_pre = self.mlp.shortcut_norm(residual)
        with _rf("mtp.ffn_norm"):
            normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)
        if isinstance(self.mlp, MistralLatentMoE):
            with _rf("mtp.shortcut_norm"):
                if self.has_shortcut:
                    assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                    routed_in = routed_pre if routed_pre is not None else self.mlp.shortcut_norm(shortcut_in)
                else:
                    routed_in = normed_ffn
            with _rf("mtp.moe"):
                routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            with _rf("mtp.moe_add"):
                ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class MistralLarge5MTPModel(nn.Module):
    """Inner model container for `MistralLarge5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): MistralLarge5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self._prefill_rows: torch.Tensor | None = None

    def set_prefill_rows(self, rows: torch.Tensor) -> None:
        """MTPSpeculator binds its last_token_indices buffer ([max_num_reqs] int64, updated in place every step):
        the only rows of this model's output that the speculator reads."""
        self._prefill_rows = rows

    def _rows_to_keep(self, num_tokens: int) -> torch.Tensor | None:
        if (
            not _MTP_PRUNE
            or self._prefill_rows is None
            or num_tokens < _MTP_PRUNE_MIN
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        last = self.layers[str(self.layer_offset + self.config.num_hidden_layers - 1)]
        n = _num_reqs_of(last.self_attn.attn.layer_name)
        if n is None or not 0 < n <= self._prefill_rows.shape[0]:
            return None
        return self._prefill_rows[:n]

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _quantized_input(
        self, embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The normed [embeds, hidden_states] as the input of eagle_linear's MXFP8 twin, or None: not for this call."""
        from vllm.models.mistral.mistral_large5.nvidia import mtp_fast, wide_hq

        mode, min_rows = wide_hq.mode_of(self.eagle_linear)
        rows = (embeds, hidden_states)
        if (
            mode != 2
            or self.norm_e is None
            or self.norm_h is None
            or embeds.shape[0] < min_rows
            or any(t.dim() != 2 or t.dtype != torch.bfloat16 or t.stride(1) != 1 for t in rows)
        ):
            return None
        q, s = mtp_fast.eagle_input_mx8(embeds, self.norm_e, hidden_states, self.norm_h)
        return q, s.view(torch.int32)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        with _rf("mtp.embed_norm_eh"):
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            quantized = self._quantized_input(inputs_embeds, hidden_states) if _MTP_HQ else None
            if quantized is None and self.norm_e is not None:
                assert self.norm_h is not None
                inputs_embeds = self.norm_e(inputs_embeds)
                hidden_states = self.norm_h(hidden_states)

        with _rf("mtp.eagle_linear"):
            if quantized is not None:
                x = self.eagle_linear.quant_method._mx8.run_q(*quantized)
            else:
                x = self.eagle_linear(inputs_embeds, hidden_states)
        residual: torch.Tensor | None = None
        num_tokens = x.shape[0]
        rows = self._rows_to_keep(num_tokens)
        nl = self.config.num_hidden_layers
        for i in range(nl):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual, rows if i == nl - 1 else None)
        with _rf("mtp.final_norm"):
            if residual is not None:
                x, _ = self.norm(x, residual)
            else:
                x = self.norm(x)
        if rows is not None:
            # full-size output, valid at `rows` only (the speculator reads nothing else)
            out = x.new_empty(num_tokens, x.shape[-1])
            out.index_copy_(0, rows, x)
            return out
        return x


class MistralLarge5MTP(nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for ML5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, "ML5 MTP requires a speculative config"
        assert speculative_config.draft_model_config is not None, (
            "ML5 MTP requires a draft model config"
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))
            draft_load_config = (
                speculative_config.draft_load_config or vllm_config.load_config
            )
            exclude_ml5_draft_latent_projections_without_fp8_scales(
                draft_quant_config,
                draft_model_config,
                str(draft_load_config.load_format),
            )

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = MistralLarge5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        # Unquantized placeholder replaced by `load_eagle_model` with target lm_head.
        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )
        self.fc_3tap: nn.Parameter | None = None
        self.target_taps: torch.Tensor | None = None
        # (target logits_int4_draft module, token ids) set by MTPSpeculator when VLLM_ML5_DRAFT_VOCAB is used
        self.draft_head: tuple | None = None
        if _MTP_OVERLAY:
            from safetensors import safe_open

            with safe_open(_MTP_OVERLAY, "pt", device="cpu") as f:
                has_fc = "mtp_fc_3tap.weight" in f.keys()
            if has_fc:
                h = draft_hf_config.hidden_size
                self.fc_3tap = nn.Parameter(
                    torch.empty(h, 3 * h, dtype=vllm_config.model_config.dtype),
                    requires_grad=False,
                )
                if os.environ.get("VLLM_ML5_FC3TAP_INT4", "0") == "1" and draft_quant_config is not None:
                    from vllm.model_executor.layers.linear import ReplicatedLinear

                    # "logits_int4" in the prefix selects the INT4 g32 online method (as the INT4 lm_head)
                    self.fc_3tap_lin = ReplicatedLinear(
                        3 * h, h, bias=False, quant_config=draft_quant_config,
                        prefix=maybe_prefix(prefix, "logits_int4_fc3tap"),
                    )

    def fuse_target_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """First-draft-step input from the target taps (identity without the 3-tap overlay)."""
        if self.fc_3tap is None or self.target_taps is None:
            return hidden_states
        with _rf("mtp.fuse3tap"):
            return self._fuse_target_hidden(hidden_states)

    def _fuse_target_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        n = hidden_states.shape[0]
        tw = getattr(self, "_fc3_twin", None)
        if tw is not None and n >= _MTP_TWIN_MIN and hidden_states.stride(1) == 1:
            from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8
            from vllm.models.mistral.mistral_large5.nvidia.mtp_fast import fc3_input, fc3_input_mx8

            if _MTP_HQ and trunk_mx8._hq_capable(tw):
                q, s = fc3_input_mx8(self.target_taps[:n], hidden_states)
                return tw.run_q(q, s.view(torch.int32)) + hidden_states
            return tw.run(fc3_input(self.target_taps[:n], hidden_states)) + hidden_states
        h = hidden_states.float()
        h = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(hidden_states.dtype)
        cat = torch.cat((self.target_taps[:n].reshape(n, -1), h), dim=-1)
        lin = getattr(self, "fc_3tap_lin", None)
        if lin is not None:
            return lin(cat)[0] + hidden_states
        return torch.nn.functional.linear(cat, self.fc_3tap) + hidden_states

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with _rf("mtp.forward"):
            return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        with _rf("mtp.logits"):
            return self._compute_logits(hidden_states)

    def _compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self.draft_head is not None:
            head, ids = self.draft_head
            small, _ = head(hidden_states)
            out = torch.full(
                (hidden_states.shape[0], self.config.vocab_size),
                float("-inf"),
                dtype=torch.float32,
                device=hidden_states.device,
            )
            return out.index_copy_(1, ids, small.float())
        return self.logits_processor(self.lm_head, hidden_states)

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_")

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if hasattr(weights, "filtered"):
            mtp_weights = weights.filtered(self.is_checkpoint_tensor_used)
        else:
            mtp_weights = (
                (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
            )
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        extra_loaded: set[str] = set()
        if _MTP_OVERLAY:
            from safetensors import safe_open

            ovl = safe_open(_MTP_OVERLAY, "pt", device="cpu")
            ovl_names = set(ovl.keys())
            replaced: list[str] = []

            def _overlaid(it):
                for name, w in it:
                    if name in ovl_names:
                        replaced.append(name)
                        yield name, ovl.get_tensor(name)
                    else:
                        yield name, w

            mtp_weights = _overlaid(mtp_weights)
            if self.fc_3tap is not None:
                w3 = ovl.get_tensor("mtp_fc_3tap.weight")
                lin = getattr(self, "fc_3tap_lin", None)
                if lin is not None:
                    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

                    p = lin.weight
                    getattr(p, "weight_loader", default_weight_loader)(p, w3.to(p.dtype))
                    for pn, _ in lin.named_parameters():
                        extra_loaded.add(f"fc_3tap_lin.{pn}")
                    if _MTP_TWIN:
                        # round 11: the INT4 linear serves decode; prefill calls of >= _MTP_TWIN_MIN rows take the
                        # MXFP8 twin, as with the BF16 weight
                        from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8 as _tm

                        q3, s3 = _tm.quantize_mxfp8_rows(w3.to(self.fc_3tap.dtype), self.fc_3tap.device)
                        object.__setattr__(self, "_fc3_twin", _tm._Mx8Twin(q3, s3, [q3.shape[0]], self.fc_3tap.dtype))
                    # the BF16 parameter is not used: keep it empty
                    self.fc_3tap = nn.Parameter(torch.empty(0, dtype=w3.dtype, device=self.fc_3tap.device),
                                                requires_grad=False)
                else:
                    self.fc_3tap.data.copy_(w3)
                    if _MTP_TWIN:
                        from vllm.models.mistral.mistral_large5.nvidia import trunk_mx8 as _tm

                        q3, s3 = _tm.quantize_mxfp8_rows(self.fc_3tap.data, self.fc_3tap.device)
                        # not a submodule: the loader / named_parameters never see it
                        object.__setattr__(self, "_fc3_twin", _tm._Mx8Twin(q3, s3, [q3.shape[0]], self.fc_3tap.dtype))
                extra_loaded.add("fc_3tap")
        prepared = prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            mtp_weights,
            lambda raw_name: map_ml5_mtp_weight_name(
                raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
            ),
        )
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        if _MTP_OVERLAY:
            import logging

            logging.getLogger("vllm").warning(
                "ML5 MTP overlay %s: replaced %d checkpoint tensors, fc_3tap=%s",
                _MTP_OVERLAY, len(replaced), self.fc_3tap is not None,
            )
        # embed_tokens and lm_head are shared from the target by `load_eagle_model`.
        return loaded | extra_loaded | {"model.embed_tokens.weight", "lm_head.weight"}
