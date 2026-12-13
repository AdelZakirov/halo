"""Memory as vectors. The first session ends with `count` learned slot embeddings; the model's normed last hidden
states at those slots, through a learned map and the model's embedding norm, are the memory. A second session takes the
memory's vectors as input embeddings where its first user message's content starts, so it reads them with its own
attention as it would read the notes put there as text, or a memory layer reads them with a VectorRead of its own."""

import torch
import torch.nn.functional as F
from torch import nn


class SlotMemory(nn.Module):
    """The slots' embeddings, before the model's embedding norm, and the map from the slots' last hidden states to the
    memory's vectors, which starts as the identity."""

    def __init__(self, count: int, hidden_size: int):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(count, hidden_size))
        self.map = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.map.weight)


class VectorRead(nn.Module):
    """Attention of each token over its row's memory vectors, with no order among them, added to the hidden state by a
    memory layer. The output projection starts at zero, so the model computes what it did before training."""

    def __init__(self, hidden_size: int, heads: int, head_dim: int):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.norm, self.vector_norm = nn.RMSNorm(hidden_size), nn.RMSNorm(hidden_size)
        self.query = nn.Linear(hidden_size, heads * head_dim, bias=False)
        self.key_value = nn.Linear(hidden_size, 2 * heads * head_dim, bias=False)
        self.out = nn.Linear(heads * head_dim, hidden_size, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, hidden: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
        """hidden [batch, tokens, hidden_size], vectors [batch, count, hidden_size]; returns hidden's shape."""
        batch, tokens, _ = hidden.shape
        q = self.query(self.norm(hidden)).view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        kv = self.key_value(self.vector_norm(vectors.to(hidden.dtype)))
        k, v = kv.view(batch, -1, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).flatten(-2))


def _layout(at: torch.Tensor, tokens: int, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For rows of `tokens` with `count` positions inserted before each row's position `at`: per new position, the old
    position it takes, the inserted position it takes, and whether it is inserted."""
    new = torch.arange(tokens + count, device=at.device)[None]
    offset = new - at[:, None]
    inserted = (offset >= 0) & (offset < count)
    source = torch.where(offset >= count, new - count, new).clamp(max=tokens - 1)
    return source, offset.clamp(0, count - 1), inserted


def insert_vectors(embeds: torch.Tensor, at: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """embeds [rows, tokens, hidden] with each row's vectors [rows, count, hidden] inserted before its position `at`
    [rows] (at most `tokens`), in embeds' dtype."""
    rows, tokens, hidden = embeds.shape
    source, slot, inserted = _layout(at, tokens, vectors.shape[1])
    kept = embeds.gather(1, source[..., None].expand(-1, -1, hidden))
    placed = vectors.to(embeds.dtype).gather(1, slot[..., None].expand(-1, -1, hidden))
    return torch.where(inserted[..., None], placed, kept)


def insert_fill(values: torch.Tensor, at: torch.Tensor, count: int, fill: float) -> torch.Tensor:
    """values [rows, tokens] with `count` copies of `fill` inserted before each row's position `at` [rows]."""
    source, _, inserted = _layout(at, values.shape[1], count)
    return torch.where(inserted, fill, values.gather(1, source))
