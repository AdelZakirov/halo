"""Checks a vLLM sample against the HF model: rescores each response that looped.vllm_sample wrote with `--logprobs`
under looped.evaluate's model (stock, looped or adapted) in one full forward, and reports how far vLLM's log-probability
of every sampled token lies from the HF one. Stock gpt-oss gives the floor the two engines' kernels leave (vLLM runs the
experts in MXFP4, the HF model dequantized to bf16); a correct loop in vLLM stays near that floor.

  python -m looped.engine_check <prompts.jsonl> <responses.jsonl> --model <dir> [--loop <dir> --passes T] [--limit 64]
"""

import argparse
import json
import logging
from pathlib import Path

import torch

from halo.log import configure_cli_logging
from looped.evaluate import load_variant

logger = logging.getLogger(__name__)


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("responses", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--loop")
    parser.add_argument("--passes", type=int)
    parser.add_argument("--adapter")
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()

    with args.prompts.open() as file:
        prompts = {row["id"]: row["prompt_ids"] for row in map(json.loads, file)}
    with args.responses.open() as file:
        responses = [json.loads(line) for line, _ in zip(file, range(args.limit), strict=False)]
    model = load_variant(args.model, args.loop, args.passes, args.adapter)
    gaps = []
    with torch.no_grad():
        for response in responses:
            prompt, tokens = prompts[response["id"]], response["token_ids"]
            ids = torch.tensor([prompt + tokens], device="cuda")
            logits = model(input_ids=ids).logits[0, len(prompt) - 1 : -1].float()
            scored = logits.log_softmax(-1).gather(-1, ids[0, len(prompt) :, None])[:, 0]
            gaps.append((scored - torch.tensor(response["logprobs"], device="cuda")).abs().cpu())
    gap = torch.cat(gaps)
    logger.info(
        json.dumps(
            {
                "responses": len(responses),
                "tokens": gap.numel(),
                "mean_abs_gap": round(gap.mean().item(), 5),
                "p99_abs_gap": round(gap.quantile(0.99).item(), 4),
                "share_over_0.1": round((gap > 0.1).float().mean().item(), 5),
                "max_abs_gap": round(gap.max().item(), 3),
                "args": vars(args),
            },
            default=str,
        )
    )


if __name__ == "__main__":
    main()
