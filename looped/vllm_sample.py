"""Samples gpt-oss or SmolLM3 responses with vLLM's offline engine from a prompt file of token ids (looped.data prompts). Runs in
the vLLM image, which has no Halo, so it imports nothing from it. Each prompt draws `--n` responses at temperature 1,
top-p 1 with a seed of its own; prompts run in chunks, and a restart skips the problems already written. `--loop` serves
the looped model (looped.vllm_loop) at `--passes`, and a stock SmolLM3 runs on the same looped class without a loop, so
stock and loop share their engine code; `--lora` serves the stock model with a PEFT adapter; `--logprobs` keeps
each sampled token's log-probability.

  python -m looped.vllm_sample <prompts.jsonl> <responses.jsonl> --model <dir> [--n 4] [--max-tokens 4096]
      [--loop <dir> --passes T | --lora <dir>] [--logprobs]
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path

from transformers import AutoConfig
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest

from looped.response_format import uses_think_tags
from looped.vllm_loop import register_looped_models

logger = logging.getLogger(__name__)


def _is_smollm3(model: str) -> bool:
    return "SmolLM3ForCausalLM" in (AutoConfig.from_pretrained(model).architectures or [])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=6144)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=2000)
    parser.add_argument("--loop", help="a loop directory (loop.json and the bridge's weights) to serve the loop from")
    parser.add_argument("--lora", help="a PEFT adapter directory to serve the stock model with")
    parser.add_argument("--passes", type=int, help="the loop's passes, the spec's when unset")
    parser.add_argument("--logprobs", action="store_true", help="write each sampled token's log-probability")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--first-index", type=int, default=0, help="the file's first prompt's index in the whole set, which seeds it"
    )
    args = parser.parse_args()

    with args.prompts.open() as file:
        rows = [json.loads(line) for line in file]
    done = set()
    if args.out.exists():
        with args.out.open() as file:
            done = {json.loads(line)["id"] for line in file}
    order = {row["id"]: args.first_index + index for index, row in enumerate(rows)}
    rows = [row for row in rows if row["id"] not in done]
    logger.info(f"{len(rows)} prompts to sample, {len(done)} already written")

    if args.loop is not None and args.lora is not None:
        raise ValueError("--loop and --lora are two different policies: pass one")
    overrides, lora = {}, {}
    if args.lora is not None:
        with (Path(args.lora) / "adapter_config.json").open() as file:
            rank = json.load(file)["r"]
        # vLLM takes a power-of-two rank cap; a smaller adapter fits under it.
        lora = {"enable_lora": True, "max_loras": 1, "max_lora_rank": 1 << (rank - 1).bit_length()}
    if args.loop is not None or _is_smollm3(args.model):
        # The engine core must run in this process, where the looped class is registered.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        register_looped_models()
    if args.loop is not None:
        overrides = {"loop_dir": str(Path(args.loop).resolve()), "loop_passes": args.passes}
    llm = LLM(
        model=args.model,
        hf_overrides=overrides,
        max_model_len=args.max_model_len,
        seed=args.seed,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        **lora,
    )
    request = LoRARequest("policy", 1, str(Path(args.lora).resolve())) if args.lora is not None else None
    tokenizer = llm.get_tokenizer()
    ends = ("<|im_end|>",) if uses_think_tags(tokenizer) else ("<|return|>", "<|call|>")
    stops = [tokenizer.convert_tokens_to_ids(token) for token in ends]
    for first in range(0, len(rows), args.chunk):
        chunk = rows[first : first + args.chunk]
        params = [
            SamplingParams(
                n=args.n,
                temperature=args.temperature,
                logprobs=0 if args.logprobs else None,
                top_p=1.0,
                max_tokens=args.max_tokens,
                seed=args.seed * 1_000_003 + order[row["id"]],
                stop_token_ids=stops,
                skip_special_tokens=False,
                detokenize=False,
            )
            for row in chunk
        ]
        started = time.monotonic()
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=row["prompt_ids"]) for row in chunk], params, lora_request=request
        )
        produced = 0
        with args.out.open("a") as file:
            for row, output in zip(chunk, outputs, strict=True):
                for sample, completion in enumerate(output.outputs):
                    tokens = list(completion.token_ids)
                    produced += len(tokens)
                    file.write(
                        json.dumps(
                            {
                                "set": row["set"],
                                "id": row["id"],
                                "sample": sample,
                                "token_ids": tokens,
                                "finish_reason": completion.finish_reason,
                                **(
                                    {
                                        "logprobs": [
                                            entry[token].logprob
                                            for entry, token in zip(completion.logprobs, tokens, strict=True)
                                        ]
                                    }
                                    if args.logprobs
                                    else {}
                                ),
                            }
                        )
                        + "\n"
                    )
        elapsed = time.monotonic() - started
        logger.info(
            f"{first + len(chunk)}/{len(rows)} prompts: {produced} tokens in {elapsed:.0f} s "
            f"({produced / elapsed:.0f} tok/s)"
        )


if __name__ == "__main__":
    main()
