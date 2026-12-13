"""`grouped_eager`: GPT-OSS's eager attention with its sinks, computed the way a flash kernel computes it: each key/value
head's query heads stacked into one matmul that reads the cache once (stock eager copies it once per query head), and
the logits, mask, sinks and softmax in fp32 (stock eager rounds them to bf16, a step of 0.125 at a logit of 20), with
the probabilities cast to the value dtype for the value matmul. For inference: the softmax runs in place on the one
fp32 logits tensor, which a long prefill chunk makes the largest allocation. Registered with transformers at import,
for `attn_implementation="grouped_eager"`."""

import torch
from transformers import AttentionInterface
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface, eager_mask

NAME = "grouped_eager"


def grouped_eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """query [B, H, q, D], key and value [B, K, L, D], H = K * G with query head h reading key head h // G. Raises
    under autograd, which the in-place softmax would break."""
    if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad):
        raise RuntimeError(f"{NAME} attention has no backward; train with attn_implementation='eager'.")
    batch, heads, length, dim = query.shape
    kv_heads = key.shape[1]
    groups = heads // kv_heads
    stacked = query.reshape(batch, kv_heads, groups * length, dim).float()
    probs = torch.matmul(stacked, key.float().transpose(2, 3)).view(batch, kv_heads, groups, length, -1)
    probs.mul_(scaling)
    if attention_mask is not None:
        probs.add_(attention_mask[:, :, None])
    sinks = module.sinks.float().view(1, kv_heads, groups, 1, 1)
    top = torch.maximum(probs.amax(dim=-1, keepdim=True), sinks)
    probs.sub_(top).exp_()
    probs.div_(probs.sum(dim=-1, keepdim=True).add_((sinks - top).exp()))
    output = torch.matmul(probs.to(value.dtype).view(batch, kv_heads, groups * length, -1), value)
    return output.view(batch, heads, length, dim).transpose(1, 2).contiguous(), None


AttentionInterface.register(NAME, grouped_eager_attention)
if NAME not in ALL_MASK_ATTENTION_FUNCTIONS:
    AttentionMaskInterface.register(NAME, eager_mask)
