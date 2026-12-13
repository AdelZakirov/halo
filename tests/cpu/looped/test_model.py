"""The looped GPT-OSS on a tiny random model: an untrained bridge leaves the stock logits and greedy generations bit
for bit at any number of passes, a cached generation matches a full forward at two and three passes with a trained
bridge (sliding slots included, left-padded rows too), a saved loop loads back to the same logits, and the bridge
alone receives gradient over a frozen base; the same with the bridge's per-pass attention adapters, which leave the
first pass the stock one."""

import copy

import pytest
import torch
from transformers import GptOssConfig, GptOssForCausalLM

from looped.model import LoopSpec, install_loop, load_loop, save_loop, set_loop_passes

LAYERS = 6
WINDOW = 4
PROMPT, NEW = 5, 9


def _stock(dtype=torch.float32, seed=0) -> GptOssForCausalLM:
    config = GptOssConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=WINDOW,
        layer_types=["sliding_attention", "full_attention"] * (LAYERS // 2),
        max_position_embeddings=128,
        initializer_range=0.3,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        attn_implementation="eager",
    )
    torch.manual_seed(seed)
    return GptOssForCausalLM(config).to(dtype).eval()


def _looped(stock: GptOssForCausalLM, passes: int, trained: bool, start=2, end=4, adapter_rank=0) -> GptOssForCausalLM:
    model = copy.deepcopy(stock)
    spec = LoopSpec(start=start, end=end, passes=passes, rank=8, adapter_rank=adapter_rank, adapter_passes=passes - 1)
    bridge = install_loop(model, spec)
    if trained:
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for name, param in bridge.named_parameters():
                # Adapters at the bridge's scale swamp the layers they update and lift fp32 rounding past atol.
                scale = 0.05 if name.startswith("adapters.") else 0.5
                param.copy_(torch.randn(param.shape, generator=generator) * scale)
    return model


def _ids(rows=2, length=PROMPT + NEW, seed=3) -> torch.Tensor:
    return torch.randint(3, 96, (rows, length), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("adapter_rank", [0, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("passes", [1, 2, 3])
def test_an_untrained_bridge_keeps_the_stock_logits_bit_for_bit(dtype, passes, adapter_rank):
    stock = _stock(dtype)
    looped = _looped(stock, passes, trained=False, adapter_rank=adapter_rank)
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(looped(ids).logits, stock(ids).logits)


@pytest.mark.parametrize("adapter_rank", [0, 4])
def test_a_trained_bridge_changes_the_logits_more_with_each_pass(adapter_rank):
    stock = _stock()
    ids = _ids()
    with torch.no_grad():
        base = stock(ids).logits
        moved = [
            (_looped(stock, passes, trained=True, adapter_rank=adapter_rank)(ids).logits - base).abs().max().item()
            for passes in (1, 2, 3)
        ]
    assert moved[0] == 0.0
    assert moved[1] > 1e-3 and moved[2] > 1e-3 and moved[2] != moved[1]


def test_trained_adapters_move_the_later_passes_alone():
    """Adapters change what a later pass computes, and with them off the same bridge gives the adapterless logits."""
    stock = _stock()
    adapted = _looped(stock, 3, trained=True, adapter_rank=4)
    plain = copy.deepcopy(stock)
    install_loop(plain, LoopSpec(start=2, end=4, passes=3, rank=8)).load_state_dict(
        {name: value for name, value in adapted.model.loop.state_dict().items() if not name.startswith("adapters.")}
    )
    ids = _ids()
    with torch.no_grad():
        assert (adapted(ids).logits - plain(ids).logits).abs().max() > 1e-3
        for layers in adapted.model.loop.adapters:
            for adapters in layers:
                for adapter in adapters.values():
                    adapter.up.weight.zero_()
        assert torch.equal(adapted(ids).logits, plain(ids).logits)


@pytest.mark.parametrize("passes", [1, 3])
def test_greedy_generation_of_an_untrained_bridge_is_the_stock_one(passes):
    stock = _stock(torch.bfloat16)
    looped = _looped(stock, passes, trained=False)
    ids = _ids(length=PROMPT)
    settings = {"max_new_tokens": NEW, "do_sample": False, "eos_token_id": None, "pad_token_id": 0}
    with torch.no_grad():
        assert torch.equal(looped.generate(ids, **settings), stock.generate(ids, **settings))


@pytest.mark.parametrize("adapter_rank", [0, 4])
@pytest.mark.parametrize("passes", [2, 3])
@pytest.mark.parametrize("block", [(2, 4), (1, 5)])
def test_a_cached_generation_sees_what_a_full_forward_sees(passes, block, adapter_rank):
    """Prefill PROMPT tokens, then decode one token at a time past the sliding window: every step's logits equal the
    full forward's at that position, so each later pass's sliding and full slots hold what the pass computed. The stock
    model's own cached and full logits differ by up to 1.1e-4 here (fp32 kernels over other shapes); a pass reading
    another call's slot moves them by O(1)."""
    looped = _looped(_stock(), passes, trained=True, start=block[0], end=block[1], adapter_rank=adapter_rank)
    ids = _ids()
    with torch.no_grad():
        full = looped(ids).logits
        step = looped(ids[:, :PROMPT], use_cache=True)
        cache = step.cache
        assert len(cache.layers) == LAYERS + (passes - 1) * (block[1] - block[0])
        torch.testing.assert_close(step.logits, full[:, :PROMPT], rtol=0, atol=5e-4)
        for position in range(PROMPT, ids.shape[1]):
            step = looped(ids[:, position : position + 1], cache=cache, use_cache=True)
            torch.testing.assert_close(step.logits[:, 0], full[:, position], rtol=0, atol=5e-4)


@pytest.mark.parametrize("passes", [2, 3])
def test_greedy_generation_with_the_cache_matches_greedy_full_forwards(passes):
    """A left-padded batch through generate() with the cache picks, token for token, what argmax over a full forward
    of each unpadded row picks."""
    looped = _looped(_stock(), passes, trained=True)
    ids = _ids(length=PROMPT)
    padded = torch.cat([torch.zeros(1, 2, dtype=ids.dtype), ids[:1, : PROMPT - 2]], dim=1)
    batch = torch.cat([padded, ids[1:]])
    mask = (torch.arange(PROMPT) >= torch.tensor([[2], [0]])).long()
    settings = {"max_new_tokens": NEW, "do_sample": False, "eos_token_id": None, "pad_token_id": 0}
    with torch.no_grad():
        generated = looped.generate(batch, attention_mask=mask, **settings)[:, PROMPT:]
        for row, prompt in enumerate([ids[0, : PROMPT - 2], ids[1]]):
            sequence = prompt[None]
            for _ in range(NEW):
                sequence = torch.cat([sequence, looped(sequence).logits[:, -1:].argmax(-1)], dim=1)
            assert torch.equal(generated[row], sequence[0, len(prompt) :]), row


@pytest.mark.parametrize("adapter_rank", [0, 4])
def test_a_saved_loop_loads_back_to_the_same_logits(tmp_path, adapter_rank):
    stock = _stock()
    looped = _looped(stock, 3, trained=True, adapter_rank=adapter_rank)
    save_loop(looped, tmp_path)
    loaded = copy.deepcopy(stock)
    load_loop(loaded, tmp_path)
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(loaded(ids).logits, looped(ids).logits)
        set_loop_passes(loaded, 2)
        set_loop_passes(looped, 2)
        assert torch.equal(loaded(ids).logits, looped(ids).logits)


def test_only_the_bridge_trains_over_a_frozen_base():
    model = _looped(_stock(), 3, trained=False, adapter_rank=4)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("model.loop."))
    model.train()
    ids = _ids()
    model(ids, labels=ids).loss.backward()
    grads = {name: param.grad for name, param in model.named_parameters()}
    assert all(grad is None for name, grad in grads.items() if not name.startswith("model.loop."))
    # At zero gate only the gate sees the passes' outputs; the factors behind it start once it moves.
    assert grads["model.loop.gate"].abs().sum() > 0
    assert grads["model.loop.up.weight"].abs().sum() == 0
    assert grads["model.loop.adapters.1.0.q.up.weight"].abs().sum() == 0


def test_adapters_train_on_their_own_pass_once_the_gate_moves():
    """With the gate open every pass's adapters get gradient, through reentrant checkpointing too; the base stays frozen."""
    model = _looped(_stock(), 3, trained=False, adapter_rank=4)
    with torch.no_grad():
        model.model.loop.gate.fill_(0.5)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("model.loop."))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    ids = _ids()
    model(ids, labels=ids).loss.backward()
    grads = dict(model.named_parameters())
    for later_pass in range(2):
        for name in ("q", "k", "v", "o"):
            assert grads[f"model.loop.adapters.{later_pass}.1.{name}.up.weight"].grad.abs().sum() > 0, (
                later_pass,
                name,
            )
    assert all(param.grad is None for name, param in grads.items() if not name.startswith("model.loop."))


@pytest.mark.parametrize(
    "spec, message",
    [
        (LoopSpec(start=2, end=5), "interleaving"),
        (LoopSpec(start=4, end=8), "non-empty range"),
        (LoopSpec(start=2, end=4, passes=9, max_passes=8), "max_passes"),
        (LoopSpec(start=2, end=4, passes=3, adapter_rank=4, adapter_passes=1), "adapter_passes=1"),
    ],
)
def test_a_malformed_loop_is_refused(spec, message):
    with pytest.raises(ValueError, match=message):
        install_loop(_stock(), spec)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
