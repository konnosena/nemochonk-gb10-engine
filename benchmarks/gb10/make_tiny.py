# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Cut a small checkpoint out of the released one: its first sublayers, experts and vocabulary rows.

The trunk keeps its real sizes and weights, so a GPU with 8 GB runs the real prefill kernels on real activations.
Usage: make_tiny.py SRC OUT [--sublayers 18] [--experts 32] [--vocab 32768]
"""

import argparse
import json
import os
import re
import shutil

from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--sublayers", type=int, default=18)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--vocab", type=int, default=32768)
    a = ap.parse_args()
    with open(os.path.join(a.src, "consolidated.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    with open(os.path.join(a.src, "params.json")) as f:
        params = json.load(f)

    def keep(name: str) -> bool:
        if name in ("norm.weight", "output.weight", "tok_embeddings.weight"):
            return True
        layer = re.match(r"layers\.(\d+)\.", name)
        expert = re.search(r"\.experts\.(\d+)\.", name)
        return bool(layer) and int(layer[1]) < a.sublayers and (not expert or int(expert[1]) < a.experts)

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
                out[name] = t[:n].clone()
    params["n_layers"] = a.sublayers
    params["vocab_size"] = a.vocab
    params["hybrid_layer_pattern"] = params["hybrid_layer_pattern"][: a.sublayers]
    params["moe"]["num_experts"] = a.experts
    params["dsa"]["sharing"] = ",".join(params["dsa"]["sharing"].split(",")[: a.sublayers])
    for key in ("vision_encoder", "mtp"):
        params.pop(key, None)
    os.makedirs(a.out, exist_ok=True)
    save_file(out, os.path.join(a.out, "consolidated.safetensors"))
    with open(os.path.join(a.out, "params.json"), "w") as f:
        json.dump(params, f, indent=2)
    shutil.copy(os.path.join(a.src, "tekken.json"), a.out)


if __name__ == "__main__":
    main()
