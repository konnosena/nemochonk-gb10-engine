# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""The released DFlash2 drafter. Needs its checkpoint in DFLASH2_DIR and most of an
8 GB GPU, so it does not share a module with other engines."""

import json
import os
from pathlib import Path

import pytest
import torch

from tests.gb10.test_dflash2 import (
    assert_drafts_match_reference,
    launch,
    random_prompts,
    shutdown,
)
from tests.gb10.tiny_nemochonk import WIDE_TARGET, WIDE_TARGET_LAYER_IDS, write_target

REAL_DRAFTER = Path(os.environ.get("DFLASH2_DIR", "/models/dflash2"))


@pytest.mark.skipif(
    not (REAL_DRAFTER / "model.safetensors").exists(),
    reason="needs the DFlash2 checkpoint in DFLASH2_DIR",
)
def test_released_drafter_matches_reference(tmp_path, monkeypatch):
    """The released weights on a target of the real widths."""
    config = json.loads((REAL_DRAFTER / "config.json").read_text())
    config["num_target_layers"] = WIDE_TARGET_LAYER_IDS[-1]
    config["dflash_config"]["target_layer_ids"] = WIDE_TARGET_LAYER_IDS
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text(json.dumps(config))
    (drafter / "model.safetensors").symlink_to(REAL_DRAFTER / "model.safetensors")
    target = write_target(tmp_path / "target", overrides=WIDE_TARGET)
    llm = launch(
        target,
        str(drafter),
        gpu_memory_utilization=0.8,
        kv_cache_memory_bytes=400 << 20,
        max_num_seqs=1,
    )
    model = llm.llm_engine.model_executor.driver_worker.worker.get_model()
    for weight in (model.model.embed_tokens.weight, model.lm_head.weight):
        weight.normal_(std=0.02, generator=torch.Generator("cuda").manual_seed(0))
    try:
        assert_drafts_match_reference(
            llm,
            drafter,
            random_prompts([5, 3000], config["vocab_size"]),
            monkeypatch,
            score_atol=0.15,
        )
    finally:
        shutdown(llm)
