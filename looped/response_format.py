"""The prompt every looped run renders (one user turn under the model's template with the date pinned: gpt-oss's
harmony at low reasoning effort unless told otherwise, or SmolLM3's in thinking mode) and the reading of a generated
response: where its reasoning ends and its final answer starts, the tokens that cut reasoning short at a budget, and
those that answer with none. ResponseFormat.of picks the format from the tokenizer's vocabulary."""

import re
from dataclasses import dataclass
from pathlib import Path

HARMONY_TEMPLATE = Path(__file__).with_name("gpt-oss-harmony-dated.jinja")
THINK_TEMPLATE = Path(__file__).with_name("smollm3-dated.jinja")
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
REASONING_EFFORT = "low"
FINAL_OPENING = "<|channel|>final<|message|>"
# What the model writes itself when it ends an analysis message and opens its answer.
FORCED_ANSWER = "<|end|><|start|>assistant" + FINAL_OPENING
BOXED_OPENING = "\\boxed{"
# An empty analysis message and the final answer's opening up to its boxed value: an answer given with no reasoning.
DIRECT_ANSWER = "<|channel|>analysis<|message|>" + FORCED_ANSWER + BOXED_OPENING
THINK_CLOSE = "</think>"


def user_text(problem: str, instruction: str = INSTRUCTION) -> str:
    return f"{problem}\n\n{instruction}" if instruction else problem


def uses_think_tags(tokenizer) -> bool:
    """True for a SmolLM3-style tokenizer (reasoning inside <think> tags), False for gpt-oss's harmony."""
    vocabulary = tokenizer.get_vocab()
    return THINK_CLOSE in vocabulary and "<|channel|>" not in vocabulary


def render_prompt(tokenizer, text: str, reasoning_effort: str = REASONING_EFFORT) -> list[int]:
    """Token ids of a one-turn conversation up to the assistant's opening, as training renders its prompt part.
    SmolLM3 has no effort levels: it always renders in thinking mode."""
    template = THINK_TEMPLATE if uses_think_tags(tokenizer) else HARMONY_TEMPLATE
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        chat_template=template.read_text(),
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
        enable_thinking=True,
        tokenize=True,
        return_dict=False,
    )


_HARMONY_RESPONSE = re.compile(
    r"<\|channel\|>analysis<\|message\|>(?P<thinking>.*?)<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>"
    r"(?P<final>.*?)<\|return\|>",
    re.S,
)
_HARMONY_CUT = re.compile(
    r"<\|channel\|>analysis<\|message\|>(?P<thinking>(?:(?!<\|end\|>).)*)"
    r"(?:<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>(?P<final>(?:(?!<\|return\|>).)*))?",
    re.S,
)
_THINK_RESPONSE = re.compile(r"<think>(?P<thinking>.*?)</think>(?P<final>.*?)<\|im_end\|>", re.S)
_THINK_CUT = re.compile(r"<think>(?P<thinking>(?:(?!</think>).)*)(?:</think>(?P<final>(?:(?!<\|im_end\|>).)*))?", re.S)


@dataclass(frozen=True)
class ResponseFormat:
    """The ids that mark a response's structure, and the patterns that split its decoded text: `response` a whole
    one (thinking, then a final answer that ends), `cut` one the cap stopped (thinking, maybe part of an answer)."""

    final_opening: tuple[int, ...]
    forced_answer: tuple[int, ...]
    stops: frozenset[int]
    response: re.Pattern = _HARMONY_RESPONSE
    cut: re.Pattern = _HARMONY_CUT
    think_tags: bool = False

    @classmethod
    def of(cls, tokenizer) -> "ResponseFormat":
        def ids(text: str) -> tuple[int, ...]:
            return tuple(tokenizer.encode(text, add_special_tokens=False))

        if uses_think_tags(tokenizer):
            return cls(
                final_opening=ids(THINK_CLOSE),
                forced_answer=ids("\n" + THINK_CLOSE + "\n"),
                stops=frozenset({tokenizer.convert_tokens_to_ids("<|im_end|>")}),
                response=_THINK_RESPONSE,
                cut=_THINK_CUT,
                think_tags=True,
            )
        stops = frozenset(tokenizer.convert_tokens_to_ids(token) for token in ("<|return|>", "<|call|>"))
        return cls(final_opening=ids(FINAL_OPENING), forced_answer=ids(FORCED_ANSWER), stops=stops)

    def answer_start(self, generated: list[int]) -> int | None:
        """Index of the first answer token after the final channel's opening, or None while none opened."""
        width = len(self.final_opening)
        for index in range(len(generated) - width + 1):
            if tuple(generated[index : index + width]) == self.final_opening:
                return index + width
        return None

    def completion(self, thinking: str, final: str) -> dict:
        """The assistant message that renders back to this reasoning and answer under the format's template."""
        if self.think_tags:
            return {"role": "assistant", "content": f"<think>{thinking}</think>{final}"}
        return {"role": "assistant", "thinking": thinking, "content": final}
