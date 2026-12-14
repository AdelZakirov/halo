"""Averages the weights of fine-tunes of one base (a model soup) into a new model directory.

  python extract/soup.py <out dir> <model dir> <model dir> [...]

Every model must hold the same tensors; the first model's config, tokenizer and template files are copied beside.
"""

# ruff: noqa: T201  (a CLI: printed results are its interface)

import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file


def main():
    out, models = sys.argv[1], sys.argv[2:]
    total = None
    for path in models:
        weights = load_file(os.path.join(path, "model.safetensors"))
        if total is None:
            total = {k: v.float() for k, v in weights.items()}
            dtypes = {k: v.dtype for k, v in weights.items()}
        elif weights.keys() != total.keys():
            raise ValueError(f"{path} holds other tensors than {models[0]}")
        else:
            for k, v in weights.items():
                total[k] += v.float()
    os.makedirs(out, exist_ok=True)
    save_file(
        {k: (v / len(models)).to(dtypes[k]) for k, v in total.items()},
        os.path.join(out, "model.safetensors"),
        metadata={"format": "pt"},
    )
    for f in os.listdir(models[0]):
        if f.endswith((".json", ".jinja", ".model", ".txt")):
            shutil.copy(os.path.join(models[0], f), out)
    print(f"averaged {len(models)} models into {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
