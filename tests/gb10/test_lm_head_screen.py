# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Rotated lm_head: the full product against the weights, the staged screen against the full product."""

import math

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia.lm_head_screen import (
    RotatedHead,
    load_moment,
    save_moment,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
VOCAB = 8192


@pytest.fixture(scope="module")
def head():
    g = torch.Generator("cuda").manual_seed(0)
    # a falling spectrum and logits of a wide range, as in the model
    fall = 1 / torch.arange(1, 3073, device="cuda")
    mix = torch.linalg.qr(torch.randn(3072, 3072, device="cuda", generator=g))[0]
    weight = (torch.randn(VOCAB, 3072, device="cuda", generator=g) * fall) @ mix
    hidden = lambda n: (torch.randn(n, 3072, device="cuda", generator=g) * fall) @ mix * 8
    calibration = hidden(8192)
    moment = calibration.T.double() @ calibration.double() / len(calibration)
    return RotatedHead(weight, moment, calibration.mean(0)), weight, hidden


@pytest.mark.parametrize("rows", [1, 16, 20, 70])
def test_full_product_is_close_to_the_weights(head, rows):
    rotated, weight, hidden = head
    h = hidden(rows)
    want = h @ weight.T
    err = rotated.full(h) - want
    assert float(err.std() / want.std()) < 0.03


@pytest.mark.parametrize("rows", [1, 3, 16])
def test_screen_keeps_the_full_logits_of_all_tokens_near_the_top(head, rows):
    rotated, _, hidden = head
    h, cut = hidden(rows), math.log(200)
    full, got = rotated.full(h), rotated.screened(h, [cut] * rows)
    kept = got.isfinite()
    assert bool(kept[full >= full.amax(1, keepdim=True) - cut].all())
    if rows <= 4:  # with more rows, few of these tokens are far from the top of all of them
        assert float(kept.float().mean()) < 0.5
    torch.testing.assert_close(got[kept], full[kept], rtol=0, atol=1e-3)


@pytest.mark.parametrize("rows", [3, 40])
def test_screen_looks_for_the_top_among_the_allowed_tokens(head, rows):
    rotated, _, hidden = head
    h, cut = hidden(rows), math.log(200)
    full = rotated.full(h)
    allowed = torch.ones(2, VOCAB, dtype=torch.bool, device="cuda")
    allowed[1, full[1].topk(100).indices] = False
    bits = (allowed.view(2, -1, 32).long() << torch.arange(32, device="cuda")).sum(-1)
    masks = torch.where(bits >= 2**31, bits - 2**32, bits).int()
    got = rotated.screened(h, [cut] * rows, masks, [0, 1] + [-1] * (rows - 2))
    full[1].masked_fill_(~allowed[1], -math.inf)
    assert not bool((got[1].isfinite() & ~allowed[1]).any())
    assert bool(got.isfinite()[full >= full.amax(1, keepdim=True) - cut].all())


def test_moment_file(tmp_path, monkeypatch):
    path = tmp_path / "head_moment.safetensors"
    monkeypatch.setenv("VLLM_ML5_HEAD_SCREEN", str(path))
    assert load_moment() is None
    rows = torch.randn(4096, 3072, dtype=torch.float64) * torch.logspace(-2, 2, 3072)
    want = rows.T @ rows / len(rows)
    save_moment(str(path), want, rows.mean(0))
    with torch.device("cuda"):  # as in the constructor of the model
        moment, mean = load_moment()
    scale = want.diagonal().sqrt()
    torch.testing.assert_close(moment / scale / scale[:, None], want / scale / scale[:, None], rtol=0, atol=2**-11)
    torch.testing.assert_close(mean, rows.mean(0).float())
