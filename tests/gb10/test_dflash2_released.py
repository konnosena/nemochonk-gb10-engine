# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""The released DFlash2 drafter with the engine flags of scripts/serve_gb10.sh. Needs
its checkpoint in DFLASH2_DIR and most of an 8 GB GPU."""

import json
import multiprocessing
import os
import runpy
from pathlib import Path

import pytest
import torch

from tests.gb10.tiny_nemochonk import WIDE_TARGET, WIDE_TARGET_LAYER_IDS, write_target

ROOT = Path(__file__).parents[2]
REAL_DRAFTER = Path(os.environ.get("DFLASH2_DIR", "/models/dflash2"))


def check_drafts(target: str, drafter: Path) -> None:
    tiny_engine = runpy.run_path(str(ROOT / "benchmarks/gb10/tiny_engine.py"))
    script = (ROOT / "scripts/serve_gb10.sh").read_text(encoding="utf-8")
    os.environ.update(tiny_engine["serve_env"](script, None))
    # The default allocator unmaps what it frees, so that stale pointers fault.
    del os.environ["PYTORCH_CUDA_ALLOC_CONF"]

    from tests.gb10.test_dflash2 import (
        assert_drafts_match_reference,
        launch,
        random_prompts,
    )

    llm = launch(
        target,
        str(drafter),
        gpu_memory_utilization=0.8,
        kv_cache_memory_bytes=400 << 20,
        max_num_seqs=1,
    )
    model = llm.llm_engine.model_executor.driver_worker.worker.get_model()
    model.model.embed_tokens.weight.normal_(std=0.02)
    # Logits come from an INT4 copy of the LM head. Scale its dummy weights to a
    # realistic size and hand the reference what the kernel makes of them.
    (head,) = model.lm_head._mxfp8_head
    head.weight_scale.mul_(32)
    eye = torch.eye(head.input_size, dtype=torch.bfloat16, device="cuda")
    for i, rows in enumerate(eye.split(256)):
        model.lm_head.weight[:, 256 * i :][:, :256] = head(rows)[0].T
    with pytest.MonkeyPatch.context() as monkeypatch:
        assert_drafts_match_reference(
            llm,
            drafter,
            # 300 tokens: an expert step below the size of the fused prefill kernel.
            random_prompts([300, 3000], model.config.vocab_size),
            monkeypatch,
            score_atol=0.15,
        )


@pytest.mark.skipif(
    not (REAL_DRAFTER / "model.safetensors").exists(),
    reason="needs the DFlash2 checkpoint in DFLASH2_DIR",
)
def test_released_drafter_matches_reference(tmp_path):
    """The released weights on a target of the real widths and quantization."""
    config = json.loads((REAL_DRAFTER / "config.json").read_text())
    config["num_target_layers"] = WIDE_TARGET_LAYER_IDS[-1]
    config["dflash_config"]["target_layer_ids"] = WIDE_TARGET_LAYER_IDS
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text(json.dumps(config))
    (drafter / "model.safetensors").symlink_to(REAL_DRAFTER / "model.safetensors")
    target = write_target(tmp_path / "target", overrides=WIDE_TARGET)
    # The engine reads its flags at import.
    process = multiprocessing.get_context("spawn").Process(
        target=check_drafts, args=(target, drafter)
    )
    process.start()
    process.join()
    assert process.exitcode == 0, "see the engine's output above"
