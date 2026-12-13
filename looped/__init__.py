"""Looped GPT-OSS: a frozen gpt-oss whose middle decoder layers run several times per forward, joined by a small
trained bridge (looped.model), with its training (looped.train), generation under a reasoning budget (looped.generate)
and evaluation (looped.evaluate)."""
