"""Opens a gated memory run's gate more where its memory holds something: scales the gate's `found` weights, which
read how much each head's read holds under a token's query and add nothing with an empty memory, so a first
conversation runs as before while a later question that finds its fact opens the gate and the adapters more often.
Writes a copy of the run with the scaled memory.pt (its config records the scale) and the run's other files:
    python -m memory.gate_scale runs/mem-persona-gate/output runs/mem-persona-final/output --found-scale 3
"""

import argparse
import logging
import shutil
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def scale_found(saved: dict, factor: float) -> dict:
    """The saved memory (memory.train's memory.pt contents) with its gate's found weights times factor and the scale,
    compounded with any earlier one, in its config as gate_found_scale. Raises when the memory has no gate."""
    names = [name for name in saved["memory"] if name in ("found.weight", "matrix.found.weight")]
    if len(names) != 1:
        raise ValueError(
            f"A gate scale scales a gated memory's found weights, and this memory holds {names or 'none'}: scale a "
            "run trained with gated: true."
        )
    memory = dict(saved["memory"])
    memory[names[0]] = memory[names[0]] * factor
    config = saved["config"] | {"gate_found_scale": saved["config"].get("gate_found_scale", 1.0) * factor}
    return saved | {"memory": memory, "config": config}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a memory.train output directory")
    parser.add_argument("out", type=Path, help="the directory the scaled copy is written to")
    parser.add_argument("--found-scale", type=float, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.run.resolve():
        parser.error("out is the run itself: write the scaled copy to another directory")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.run.iterdir():
        if path.is_file() and path.name != "memory.pt":
            shutil.copy2(path, args.out / path.name)
    saved = scale_found(torch.load(args.run / "memory.pt", map_location="cpu"), args.found_scale)
    torch.save(saved, args.out / "memory.pt")
    logger.info(f"{args.out}: gate_found_scale {saved['config']['gate_found_scale']}")


if __name__ == "__main__":
    main()
