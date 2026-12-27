# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Cut a small checkpoint out of the released one: its first sublayers, experts and vocabulary rows.

The trunk keeps its real sizes and weights, so a GPU with 8 GB runs the real prefill kernels on real activations.
Usage: make_tiny.py SRC OUT [--sublayers 18] [--experts 32] [--vocab 32768] [--moes N] [--mtp]
--moes keeps only the first N MoE sublayers, so that more blocks fit.
--mtp keeps the MTP layer and writes a stand-in for the 3-tap drafter: OUT/drafter.safetensors with a random mtp_fc_3tap,
so that the drafts depend on the taps, and OUT/draft_vocab.json. The taps are in blocks 3 and 21: 39 sublayers or more.
"""

import argparse
import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--sublayers", type=int, default=18)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--moes", type=int, default=1000)
    ap.add_argument("--mtp", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(a.src, "consolidated.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    with open(os.path.join(a.src, "params.json")) as f:
        params = json.load(f)

    pattern = params["hybrid_layer_pattern"][: a.sublayers]
    dropped = [i for i, kind in enumerate(pattern) if kind == "E"][a.moes :]
    sublayers = [i for i in range(len(pattern)) if i not in dropped]

    def keep(name: str) -> bool:
        if name in ("norm.weight", "output.weight", "tok_embeddings.weight"):
            return True
        layer = re.match(r"layers\.(\d+)\.(attention)?", name)
        expert = re.search(r"\.experts\.(\d+)\.", name)
        if expert and int(expert[1]) >= a.experts:
            return False
        if layer:  # a MoE is stored with the mixer before it
            return int(layer[1]) in sublayers and (bool(layer[2]) or int(layer[1]) + 1 not in dropped)
        return a.mtp and name.startswith("mtp_")

    out = {}
    for shard in sorted(set(where.values())):
        with safe_open(os.path.join(a.src, shard), "pt") as f:
            for name in filter(keep, f.keys()):
                t = f.get_slice(name)
                n = t.get_shape()[0]
                if name in ("output.weight", "tok_embeddings.weight"):
                    n = a.vocab
                elif name.endswith((".gate.weight", ".router_biases")):
                    n = a.experts
                name = re.sub(r"^layers\.(\d+)", lambda m: f"layers.{sublayers.index(int(m[1]))}", name)
                out[name] = t[:n].clone()
    params["n_layers"] = len(sublayers)
    params["vocab_size"] = a.vocab
    params["hybrid_layer_pattern"] = "".join(pattern[i] for i in sublayers)
    params["moe"]["num_experts"] = a.experts
    sharing = params["dsa"]["sharing"].split(",")
    params["dsa"]["sharing"] = ",".join(sharing[i] for i in sublayers)
    params.pop("vision_encoder", None)
    if not a.mtp:
        params.pop("mtp", None)
    os.makedirs(a.out, exist_ok=True)
    if a.mtp:
        dim = params["dim"]
        fc = torch.randn(dim, 3 * dim, generator=torch.Generator().manual_seed(0)) * 0.3 / (3 * dim) ** 0.5
        save_file({"mtp_fc_3tap.weight": fc.bfloat16()}, os.path.join(a.out, "drafter.safetensors"))
        with open(os.path.join(a.out, "draft_vocab.json"), "w") as f:
            json.dump(list(range(a.vocab // 2)), f)
    save_file(out, os.path.join(a.out, "consolidated.safetensors"))
    with open(os.path.join(a.out, "params.json"), "w") as f:
        json.dump(params, f, indent=2)
    shutil.copy(os.path.join(a.src, "tekken.json"), a.out)


if __name__ == "__main__":
    main()
