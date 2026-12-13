"""The budgeted sampler on a tiny random GPT-OSS: its hashed Gumbel noise samples the softmax, a response does not
depend on the batch around it, a budget forces the answer at exactly that length, and a run continued past a cut
prefix writes what a run made at that budget writes, looped models included."""

import copy

import pytest
import torch
from transformers import GptOssConfig, GptOssForCausalLM

from looped import generate
from looped.generate import Job, gumbel_noise, sample
from looped.model import LoopSpec, install_loop
from looped.response_format import ResponseFormat

GPT_OSS_VOCAB = 201088
# Stand-ins for the harmony ids inside the tiny vocabulary.
MARKS = ResponseFormat(final_opening=(10, 11, 12), forced_answer=(13, 14, 10, 11, 12), stops=frozenset({1}))


def _model(looped: bool = False) -> GptOssForCausalLM:
    config = GptOssConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"] * 2,
        max_position_embeddings=256,
        initializer_range=0.3,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    model = GptOssForCausalLM(config).eval()
    if looped:
        bridge = install_loop(model, LoopSpec(start=2, end=4, passes=3, rank=8))
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for param in bridge.parameters():
                param.copy_(torch.randn(param.shape, generator=generator) * 0.5)
    return model


def _prompt(length: int, seed: int) -> list[int]:
    return torch.randint(20, 96, (length,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_hashed_gumbel_max_draws_from_the_softmax():
    logits = torch.tensor([[1.0, 0.0, -1.0, 2.0]])
    keys = torch.arange(40000, dtype=torch.int64)
    noise = gumbel_noise(keys, torch.full_like(keys, 7), 4)
    counts = torch.bincount((logits + noise).argmax(-1), minlength=4).float() / len(keys)
    torch.testing.assert_close(counts, logits.softmax(-1)[0], rtol=0, atol=0.01)
    assert not torch.equal(noise, gumbel_noise(keys, torch.full_like(keys, 8), 4))


def test_hashed_gumbel_stays_finite_over_the_full_vocabulary():
    keys = torch.arange(1024, dtype=torch.int64)
    for rows in keys.split(64):
        noise = gumbel_noise(rows, rows * 3, GPT_OSS_VOCAB)
        assert torch.isfinite(noise).all(), int((~torch.isfinite(noise)).sum())
        assert noise.max() < 17.0


def test_a_response_does_not_depend_on_its_batch():
    model = _model()
    alone = Job(_prompt(6, 1), key=5, max_new=24)
    sample(model, [alone], MARKS, pad_id=0)
    crowd = [
        Job(_prompt(length, seed), key=key, max_new=new)
        for length, seed, key, new in [(3, 2, 6, 4), (9, 3, 7, 30), (6, 1, 5, 24), (5, 4, 8, 2)]
    ]
    # Chunked prefill, and the cache compacted twice as rows finish.
    sample(model, crowd, MARKS, pad_id=0, batch_size=4, prefill_tokens=8, compact_below=0.9)
    assert crowd[2].tokens == alone.tokens
    assert len(crowd[0].tokens) == 4 and len(crowd[3].tokens) == 2


@pytest.mark.parametrize("looped", [False, True])
def test_a_cache_grown_a_few_positions_at_a_time_writes_what_a_concatenated_one_does(looped, monkeypatch):
    model = _model(looped)
    jobs = {
        growth: [Job(_prompt(5 + seed, seed), key=seed, max_new=20 + 3 * seed) for seed in range(4)]
        for growth in (3, 0)
    }
    for growth, batch in jobs.items():
        monkeypatch.setattr(generate, "_GROWTH", growth)
        sample(model, batch, MARKS, pad_id=0, compact_below=0.9)
    assert [job.tokens for job in jobs[3]] == [job.tokens for job in jobs[0]]
    plain = [Job(_prompt(5 + seed, seed), key=seed, max_new=20 + 3 * seed) for seed in range(4)]
    monkeypatch.setattr(generate, "_grow_in_place", lambda cache: None)
    sample(model, plain, MARKS, pad_id=0, compact_below=0.9)
    assert [job.tokens for job in plain] == [job.tokens for job in jobs[3]]


@pytest.mark.parametrize("looped", [False, True])
def test_a_continued_cut_writes_what_a_run_at_that_budget_writes(looped):
    model = _model(looped)
    prompt, budget = _prompt(7, 9), 5
    long = Job(prompt, key=11, budget=40, answer_cap=6, max_new=60)
    short = Job(prompt, key=11, budget=budget, answer_cap=6, max_new=60)
    sample(model, [long, short], MARKS, pad_id=0)
    assert short.forced and short.reasoning == budget
    assert tuple(short.tokens[budget : budget + len(MARKS.forced_answer)]) == MARKS.forced_answer
    assert len(short.tokens) == budget + len(MARKS.forced_answer) + 6
    assert short.tokens[:budget] == long.tokens[:budget]
    cut = list(MARKS.forced_answer)
    continued = Job(
        prompt + long.tokens[:budget] + cut, key=11, offset=budget + len(cut), answer_open=True, answer_cap=6
    )
    sample(model, [continued], MARKS, pad_id=0)
    assert continued.tokens == short.tokens[budget + len(cut) :]


def test_an_untrained_loop_samples_what_the_stock_model_samples():
    stock = _model()
    looped = copy.deepcopy(stock)
    install_loop(looped, LoopSpec(start=2, end=4, passes=3, rank=8))
    jobs = {name: [Job(_prompt(5 + seed, seed), key=seed, max_new=20) for seed in range(3)] for name in ("s", "l")}
    sample(stock, jobs["s"], MARKS, pad_id=0)
    sample(looped, jobs["l"], MARKS, pad_id=0)
    assert [job.tokens for job in jobs["s"]] == [job.tokens for job in jobs["l"]]


def test_batches_stop_at_the_row_count_and_at_the_cache_positions():
    lengths = [10, 10, 20, 20, 20, 40, 40]
    assert generate._batches(lengths, batch_size=3, batch_tokens=None) == [[0, 1, 2], [3, 4, 5], [6]]
    groups = generate._batches(lengths, batch_size=100, batch_tokens=60)
    assert groups == [[0, 1, 2], [3, 4], [5], [6]]
    for group in groups:
        assert len(group) * max(lengths[at] for at in group) <= 60
    assert [at for group in groups for at in group] == list(range(len(lengths)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
