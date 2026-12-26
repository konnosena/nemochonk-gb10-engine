# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Exact-zero probe for the tensors that feed the routed / shared / dense W2.

SW2_PROBE=1 enables it.  All bookkeeping is device-side (CUDA-graph safe); a
daemon thread prints cumulative stats every SW2_PROBE_SECS seconds, bucketed by
the number of tokens M in the step (min(M, 64); bucket 0 = M > 64).
"""

import os
import threading
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

PROBE = os.environ.get("SW2_PROBE", "0").lower() in ("1", "true")
PROBE_SECS = float(os.environ.get("SW2_PROBE_SECS", "20"))
NB = 65
# routed: valid_slots, nz_sum(valid rows), unique_experts, union_nz_rows, union_active_groups, calls
_routed: torch.Tensor | None = None
# dense kinds: 0 = shared (4096), 1 = dense ffn (12288), 2 = other
# rows, nz_sum, union_nz_cols, calls, width
_dense: torch.Tensor | None = None
_started = False
_lock = threading.Lock()


def _bucket(m: int) -> int:
    return m if m <= 64 else 0


def _start(device: torch.device) -> None:
    global _routed, _dense, _started
    with _lock:
        if _started:
            return
        _routed = torch.zeros(NB, 6, dtype=torch.float64, device=device)
        _dense = torch.zeros(3, NB, 5, dtype=torch.float64, device=device)
        _started = True

    def loop() -> None:
        while True:
            time.sleep(PROBE_SECS)
            try:
                r = _routed.cpu()
                d = _dense.cpu()
            except Exception:  # noqa: BLE001
                continue
            for b in range(NB):
                c = r[b]
                if c[5] > 0:
                    K = 4096.0
                    logger.info(
                        "sw2_probe routed M=%s calls=%d slots/call=%.1f uniq/call=%.1f "
                        "row_nz=%.4f union_nz=%.4f (expert-rows read frac) "
                        "union_groups=%.4f",
                        b if b else ">64", int(c[5]), c[0] / c[5], c[2] / c[5],
                        c[1] / max(c[0] * K, 1), c[3] / max(c[2] * K, 1),
                        c[4] / max(c[2] * K / 32, 1),
                    )
            for k, name in enumerate(("shared", "dense", "other")):
                for b in range(NB):
                    c = d[k, b]
                    if c[3] > 0:
                        w = c[4] / c[3]
                        logger.info(
                            "sw2_probe %s M=%s calls=%d width=%d row_nz=%.4f union_nz=%.4f",
                            name, b if b else ">64", int(c[3]), int(w),
                            c[1] / max(c[0] * w, 1), c[2] / max(c[3] * w, 1),
                        )

    threading.Thread(target=loop, daemon=True, name="sw2_probe").start()


def probe_routed(h: torch.Tensor, topk_ids: torch.Tensor, num_experts: int) -> None:
    """h: [M*topk, K] bf16 (input of routed W2), topk_ids: [M, topk] (-1 = dropped)."""
    if not _started:
        _start(h.device)
    m = topk_ids.size(0)
    b = _bucket(m)
    S, K = h.shape
    ids = topk_ids.reshape(-1)[:S].to(torch.int64)
    valid = ids >= 0
    nz = (h.view(torch.int16) & 0x7FFF) != 0
    nzv = nz & valid[:, None]
    idx = torch.where(valid, ids, torch.full_like(ids, num_experts))
    cnt = torch.zeros(num_experts + 1, K, dtype=torch.int32, device=h.device)
    cnt.index_add_(0, idx, nzv.to(torch.int32))
    used = torch.zeros(num_experts + 1, dtype=torch.int32, device=h.device)
    used.index_add_(0, idx, valid.to(torch.int32))
    U = cnt[:num_experts] > 0
    upd = torch.stack(
        [
            valid.sum().double(),
            nzv.sum().double(),
            (used[:num_experts] > 0).sum().double(),
            U.sum().double(),
            U.view(num_experts, K // 32, 32).any(-1).sum().double(),
            torch.ones((), dtype=torch.float64, device=h.device),
        ]
    )
    _routed[b].add_(upd)


def probe_dense(x: torch.Tensor) -> None:
    """x: [M, I] bf16, input of shared-expert / dense-FFN W2."""
    if x.dim() != 2 or x.numel() == 0:
        return
    if not _started:
        _start(x.device)
    m, w = x.shape
    kind = 0 if w == 4096 else (1 if w == 12288 else 2)
    nz = (x.view(torch.int16) & 0x7FFF) != 0
    upd = torch.stack(
        [
            torch.full((), float(m), dtype=torch.float64, device=x.device),
            nz.sum().double(),
            nz.any(0).sum().double(),
            torch.ones((), dtype=torch.float64, device=x.device),
            torch.full((), float(w), dtype=torch.float64, device=x.device),
        ]
    )
    _dense[kind, _bucket(m)].add_(upd)
