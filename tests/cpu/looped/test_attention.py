"""grouped_eager computes GPT-OSS's eager attention: in fp32 the same logits as stock eager on a left-padded batch past
the sliding window, in a full forward and in a cached decode; in bf16 closer to an exact reference than stock eager,
whose bf16 logits and softmax round attention weights coarsely."""

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers import GptOssConfig, GptOssForCausalLM
from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

from looped.attention import NAME, grouped_eager_attention


def _models():
    config = GptOssConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"] * 2,
        max_position_embeddings=128,
        initializer_range=0.3,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    eager = GptOssForCausalLM(config).eval()
    with torch.no_grad():
        for layer in eager.model.layers:
            layer.self_attn.sinks.normal_()
    grouped = copy.deepcopy(eager)
    grouped.set_attn_implementation(NAME)
    return eager, grouped


def test_grouped_eager_matches_eager_in_fp32():
    eager, grouped = _models()
    assert grouped.config._attn_implementation == NAME
    ids = torch.randint(3, 96, (2, 11), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    with torch.no_grad():
        full = {
            name: model(ids, attention_mask=mask).logits for name, model in (("eager", eager), ("grouped", grouped))
        }
        torch.testing.assert_close(full["grouped"][1], full["eager"][1], rtol=0, atol=5e-5)
        torch.testing.assert_close(full["grouped"][0, 3:], full["eager"][0, 3:], rtol=0, atol=5e-5)
        decoded = {}
        for name, model in (("eager", eager), ("grouped", grouped)):
            step = model(ids[:, :6], attention_mask=mask[:, :6], use_cache=True)
            logits = [step.logits[:, -1]]
            for position in range(6, ids.shape[1]):
                step = model(
                    ids[:, position : position + 1],
                    attention_mask=mask[:, : position + 1],
                    cache=step.cache,
                    use_cache=True,
                )
                logits.append(step.logits[:, -1])
            decoded[name] = torch.stack(logits)
        torch.testing.assert_close(decoded["grouped"], decoded["eager"], rtol=0, atol=5e-5)


def test_grouped_eager_keeps_bf16_attention_closer_to_exact_than_eager():
    generator = torch.Generator().manual_seed(2)
    batch, kv_heads, groups, length, dim = 2, 2, 4, 48, 64
    query = torch.randn(batch, kv_heads * groups, length, dim, generator=generator).mul(2).to(torch.bfloat16)
    key = torch.randn(batch, kv_heads, length, dim, generator=generator).mul(2).to(torch.bfloat16)
    value = torch.randn(batch, kv_heads, length, dim, generator=generator).to(torch.bfloat16)
    module = SimpleNamespace(
        sinks=torch.randn(kv_heads * groups, generator=generator), num_key_value_groups=groups, training=False
    )
    causal = torch.ones(length, length, dtype=torch.bool).tril()
    mask = torch.zeros(batch, 1, length, length).masked_fill(~causal, torch.finfo(torch.bfloat16).min)
    scaling = dim**-0.5

    exact, _ = eager_attention_forward(
        SimpleNamespace(sinks=module.sinks.double(), num_key_value_groups=groups, training=False),
        query.double(),
        key.double(),
        value.double(),
        mask.double(),
        scaling,
    )
    stock, _ = eager_attention_forward(module, query, key, value, mask.to(torch.bfloat16), scaling)
    grouped, _ = grouped_eager_attention(module, query, key, value, mask.to(torch.bfloat16), scaling)
    stock_error = (stock.double() - exact).abs().max().item()
    grouped_error = (grouped.double() - exact).abs().max().item()
    assert grouped_error < stock_error / 2, (grouped_error, stock_error)
    assert grouped_error < 0.02, grouped_error


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
