"""A chat model behind an API: Inkling-2-Mini as OpenRouter or Hugging Face's router serve it, with reasoning off,
DeepSeek through Hugging Face's router, an OpenAI model, GPT-4o behind any OpenAI-compatible endpoint, or a model of
Nebius Token Factory. One user message in, the reply (without its reasoning) out, and every call's token use and cost
summed. Needs the backend's key (OPENROUTER_API_KEY, HF_TOKEN, OPENAI_API_KEY, GPT4O_API_KEY or NEBIUS_API_KEY) in the
environment, and for GPT-4o the endpoint's base URL, ending in /v1, in GPT4O_BASE_URL."""

import json
import logging
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

TOKEN_FACTORY = "https://api.tokenfactory.nebius.com/v1/chat/completions"
RETRIES = 9  # a call's attempts on a rate limit, a server error or a lost connection, about 1 s apart and doubling


@dataclass(frozen=True)
class Backend:
    url: str
    model: str
    key: str  # the environment variable holding the API key
    extra: dict = field(default_factory=dict)  # request fields that set reasoning and pick providers
    reasoning_model: bool = False  # an OpenAI reasoning model takes max_completion_tokens and no temperature
    url_env: str = ""  # the environment variable holding the endpoint's base URL (ending in /v1), for url


BACKENDS = {
    "openrouter": Backend(
        "https://openrouter.ai/api/v1/chat/completions",
        "thinkingmachines/inkling-2-mini",
        "OPENROUTER_API_KEY",
        # Chutes reasons with reasoning off and returns only the answer: a short one costs about 90 hidden tokens, and a
        # long one ends empty at the token limit
        {"reasoning": {"enabled": False}, "provider": {"ignore": ["chutes"]}},
    ),
    "hf": Backend(
        "https://router.huggingface.co/v1/chat/completions",
        "thinkingmachines/Inkling-2-Mini",
        "HF_TOKEN",
        {"reasoning_effort": "none"},
    ),
    **{
        name: Backend(
            "https://router.huggingface.co/v1/chat/completions", model, "HF_TOKEN", {"reasoning_effort": effort}
        )
        for name, model, effort in (
            ("hf-deepseek-flash", "deepseek-ai/DeepSeek-V4.1-Flash-1017:cheapest", "none"),
            ("hf-deepseek-pro", "deepseek-ai/DeepSeek-V4-Pro-0813:cheapest", "none"),
        )
    },
    "terra": Backend(
        "https://api.openai.com/v1/chat/completions",
        "gpt-6.1-terra",
        "OPENAI_API_KEY",
        {"reasoning_effort": "low"},
        reasoning_model=True,
    ),
    "gpt4o": Backend("", "gpt-4o-2024-11-20", "GPT4O_API_KEY", url_env="GPT4O_BASE_URL"),
    **{
        name: Backend(TOKEN_FACTORY, model, "NEBIUS_API_KEY")
        for name, model in (
            ("deepseek-flash", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
            ("minimax-flash", "MiniMaxAI/MiniMax-M3.1-Flash"),
            ("inkling-small", "thinkingmachines/Inkling-2-Small"),
        )
    },
}


def _retryable(error: Exception) -> bool:
    return not isinstance(error, urllib.error.HTTPError) or error.code == 429 or error.code >= 500


class Client:
    """A model's reply to one user message through one backend, with every call's token use and cost summed in `usage`;
    safe to call from many threads."""

    def __init__(self, backend: Backend, timeout: float = 120):
        """timeout: seconds a call may take before it is retried; a long reply needs more than the default."""
        self.backend = backend
        self.timeout = timeout
        self.key = os.environ[backend.key]
        self.url = backend.url
        if backend.url_env:
            self.url = os.environ[backend.url_env].rstrip("/") + "/chat/completions"
        self.usage = Counter()
        self._lock = threading.Lock()

    def reply(self, content: str, max_tokens: int, temperature: float = 0.0) -> str | None:
        """The reply, or None when max_tokens cut it or the call failed RETRIES times."""
        body = {"model": self.backend.model, "messages": [{"role": "user", "content": content}]}
        if self.backend.reasoning_model:
            body["max_completion_tokens"] = max_tokens
        else:
            body |= {"temperature": temperature, "max_tokens": max_tokens}
        body |= self.backend.extra
        for attempt in range(RETRIES):
            try:
                response = self._post(body)
                break
            except (urllib.error.URLError, TimeoutError) as error:
                if not _retryable(error):
                    raise
                if attempt == RETRIES - 1:
                    self._count({"failed": 1})
                    logger.warning(f"a call to {self.backend.model} failed {RETRIES} times, last with {error}")
                    return None
                # Spread, so that threads stopped by one rate limit do not all retry together.
                time.sleep(2**attempt * random.uniform(0.5, 1.5))
        usage = response.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        choice = response["choices"][0]
        cut = choice.get("finish_reason") == "length"
        self._count({
            "calls": 1,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "reasoning_tokens": details.get("reasoning_tokens") or 0,
            "cost": usage.get("cost") or 0.0,
            "cut": int(cut),
        })  # fmt: skip
        return None if cut else (choice["message"].get("content") or "").strip()

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(
            self.url,
            json.dumps(body).encode(),
            {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def _count(self, amounts: dict) -> None:
        with self._lock:
            self.usage.update(amounts)
