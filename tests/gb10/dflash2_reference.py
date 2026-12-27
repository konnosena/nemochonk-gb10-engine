# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""A plain PyTorch DFlash2 drafter: one request, no cache, FP32 arithmetic."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def _rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate [tokens, heads, dim] by its positions, halves paired."""
    half = x.shape[-1] // 2
    inv_freq = theta ** (-torch.arange(half, device=x.device).double() / half)
    angle = (positions.double()[:, None] * inv_freq).float()[:, None]
    a, b = x.split(half, dim=-1)
    return torch.cat(
        (a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()), dim=-1
    )


class ReferenceDrafter:
    def __init__(self, path: Path, embedding: torch.Tensor, head: torch.Tensor):
        self.config = json.loads((path / "config.json").read_text())
        self.dflash = self.config["dflash_config"]
        self.weights = {
            name: tensor.to(embedding.device).float()
            for name, tensor in load_file(path / "model.safetensors").items()
        }
        self.embedding, self.head = embedding, head

    def _convolve(
        self, x: torch.Tensor, name: str, side: int, coefficients: torch.Tensor
    ) -> torch.Tensor:
        """Each row mixes itself and its predecessors with per-row group weights."""
        base = self.weights[f"{name}.base_kernel"][side]
        group = self.dflash["conv_group_size"]
        out = torch.zeros_like(x)
        for tap in range(base.shape[0]):
            kernel = base[tap] + coefficients[:, side, tap].repeat_interleave(group, -1)
            out[tap:] += kernel[tap:] * x[: x.shape[0] - tap]
        return out

    def _attention(
        self, i: int, x: torch.Tensor, context: torch.Tensor, start: int
    ) -> torch.Tensor:
        """Block rows attend the context before `start` and the block up to
        themselves, all within the sliding window."""
        cfg, eps = self.config, self.config["rms_norm_eps"]
        w = {
            name: self.weights[f"layers.{i}.self_attn.{name}.weight"]
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        }
        heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        dim, theta = cfg["head_dim"], cfg["rope_theta"]
        rows = x.shape[0]
        first = max(start - cfg["sliding_window"] + 1, 0)
        kv_input = torch.cat((context[first:start], x))
        kv_pos = torch.arange(first, start + rows, device=x.device)
        q_pos = kv_pos[-rows:]
        q = _rms_norm((x @ w["q_proj"].T).view(-1, heads, dim), w["q_norm"], eps)
        k = _rms_norm(
            (kv_input @ w["k_proj"].T).view(-1, kv_heads, dim), w["k_norm"], eps
        )
        v = (kv_input @ w["v_proj"].T).view(-1, kv_heads, dim)
        q, k = _rope(q, q_pos, theta), _rope(k, kv_pos, theta)
        k, v = (t.repeat_interleave(heads // kv_heads, 1) for t in (k, v))
        distance = q_pos[:, None] - kv_pos[None]
        visible = (distance >= 0) & (distance < cfg["sliding_window"])
        out = F.scaled_dot_product_attention(
            *(t.transpose(0, 1) for t in (q, k, v)), attn_mask=visible
        )
        return out.transpose(0, 1).flatten(1) @ w["o_proj"].T

    def hidden_states(self, features: torch.Tensor, anchor: int) -> torch.Tensor:
        """Normed states of the block's mask rows, for a block that starts at
        position len(features) with the token `anchor`."""
        w, eps = self.weights, self.config["rms_norm_eps"]
        context = _rms_norm(
            features.float() @ w["fc.weight"].T, w["hidden_norm.weight"], eps
        )
        ids = torch.full(
            (self.dflash["block_size"],),
            self.dflash["mask_token_id"],
            device=features.device,
        )
        ids[0] = anchor
        x = self.embedding[ids].float()
        for i in range(self.config["num_hidden_layers"]):
            for norm, conv in (
                ("input_layernorm", "attention_conv"),
                ("post_attention_layernorm", "mlp_conv"),
            ):
                name = f"layers.{i}.{conv}"
                h = _rms_norm(x, w[f"layers.{i}.{norm}.weight"], eps)
                coefficients = (h @ w[f"{name}.kernel_projection.weight"].T).view(
                    h.shape[0], 2, self.dflash["conv_kernel_size"], -1
                )
                h = self._convolve(h, name, 0, coefficients)
                if conv == "attention_conv":
                    h = self._attention(i, h, context, features.shape[0])
                else:
                    gate, up, down = (
                        w[f"layers.{i}.mlp.{p}_proj.weight"].T
                        for p in ("gate", "up", "down")
                    )
                    h = (F.silu(h @ gate) * (h @ up)) @ down
                x = x + self._convolve(h, name, 1, coefficients)
        return _rms_norm(x, w["norm.weight"], eps)[1:]

    def draft(
        self, features: torch.Tensor, anchor: int
    ) -> tuple[list[int], torch.Tensor]:
        """The greedy drafts and, per step, the scores of the top-k candidates."""
        w = self.weights
        hidden = self.hidden_states(features, anchor)
        unary, candidates = (hidden @ self.head.float().T).topk(
            self.dflash["selector_top_k"]
        )
        state = hidden @ w["candidate_selector.hidden_projection.weight"].T
        tokens, scores, previous = [], [], anchor
        for step in range(hidden.shape[0]):
            pair = w["candidate_selector.predecessor_codebook"][previous] * state[step]
            score = unary[step] + (
                w["candidate_selector.successor_codebook"][candidates[step]] @ pair
            )
            previous = int(candidates[step][score.argmax()])
            tokens.append(previous)
            scores.append(score)
        return tokens, torch.stack(scores)
