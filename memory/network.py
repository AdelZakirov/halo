"""A memory whose state is a small network per head, f(k) = W_out silu(W_in k), in place of DeltaMemory's matrix. A
pass writes it by gradient steps on f's squared error at each token's key and value, one step per token (or per chunk
of tokens, which overshoots when a chunk's keys are alike), and reads f(q). With W_in fixed the W_out step is the delta rule on the features silu(W_in k), so the hidden size
plays the role of the key size; W_in's own step moves the features to tell the stored keys apart (TTT, Sun et al.,
2024; Titans, Behrouz et al., 2024)."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _silu_slope(x: torch.Tensor) -> torch.Tensor:
    gate = torch.sigmoid(x)
    return gate * (1 + x * (1 - gate))


def _apply(w_in: torch.Tensor, w_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """f(x) of each head: x [batch, tokens, heads, key_dim] -> [batch, tokens, heads, value_dim]."""
    return torch.einsum("bhvn,bthn->bthv", w_out, F.silu(torch.einsum("bhnk,bthk->bthn", w_in, x)))


def network_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    input_rate: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor],
    chunk: int,
    recall_q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
    """Writes each chunk of `chunk` tokens with one step on sum_t beta_t |f(k_t) - v_t|^2 / 2, taken at the weights the
    chunk starts from, each token's term divided by |silu(W_in k_t)|^2: W_out moves by that gradient, so that alone it
    would set f(k_t) to v_t at beta_t = 1, and W_in by input_rate times it. Reads q (and recall_q) at the weights after
    the chunk, which hold the chunk's later tokens too. q, k: [batch, tokens, heads, key_dim] of
    unit norm; v: [batch, tokens, heads, value_dim]; beta: [batch, tokens, heads] in [0, 1]; input_rate: [heads];
    state: (W_in [batch, heads, hidden, key_dim], W_out [batch, heads, value_dim, hidden]). Returns the reads of q
    and recall_q (None without it), [batch, tokens, heads, value_dim], and the state after the last chunk."""
    w_in, w_out = state
    reads, recalls = [], []
    for start in range(0, k.shape[1], chunk):
        part = slice(start, start + chunk)
        keys, values, rates = k[:, part], v[:, part], beta[:, part]
        before = torch.einsum("bhnk,bchk->bchn", w_in, keys)
        features = F.silu(before)
        error = torch.einsum("bhvn,bchn->bchv", w_out, features) - values
        out_rates = rates / (features.pow(2).sum(-1) + 1e-6)
        back = torch.einsum("bhvn,bchv->bchn", w_out, error) * _silu_slope(before)
        w_out = w_out - torch.einsum("bch,bchv,bchn->bhvn", out_rates, error, features)
        w_in = w_in - torch.einsum("bch,bchn,bchk->bhnk", out_rates * input_rate, back, keys)
        reads.append(_apply(w_in, w_out, q[:, part]))
        if recall_q is not None:
            recalls.append(_apply(w_in, w_out, recall_q[:, part]))
    return torch.cat(reads, 1), torch.cat(recalls, 1) if recalls else None, (w_in, w_out)


class NetworkMemory(nn.Module):
    """Writes every token into a per-head network and adds what it reads back to the hidden state, as DeltaMemory
    does with a matrix; the state is the pair (W_in, W_out). The first W_in is learned, the first W_out is zero, so an
    empty memory reads zero, and the output projection starts at zero."""

    def __init__(self, hidden_size: int, heads: int, key_dim: int, value_dim: int, hidden_dim: int, chunk: int = 1):
        super().__init__()
        self.heads, self.key_dim, self.value_dim, self.hidden_dim, self.chunk = (
            heads,
            key_dim,
            value_dim,
            hidden_dim,
            chunk,
        )
        self.norm = nn.RMSNorm(hidden_size)
        self.splits = [key_dim, key_dim, value_dim]
        self.project = nn.Linear(hidden_size, heads * sum(self.splits), bias=False)
        self.beta = nn.Linear(hidden_size, heads)
        # silu(W_in k) of a unit key then has entries of about unit scale.
        self.first_in = nn.Parameter(torch.randn(heads, hidden_dim, key_dim))
        self.log_input_rate = nn.Parameter(torch.full((heads,), math.log(0.01)))
        self.out = nn.Linear(heads * value_dim, hidden_size, bias=False)
        nn.init.zeros_(self.out.weight)

    def empty(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The state before any write, for `batch` sequences."""
        w_in = self.first_in.expand(batch, -1, -1, -1)
        return w_in, w_in.new_zeros(batch, self.heads, self.value_dim, self.hidden_dim)

    def forward(
        self,
        hidden: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        write: bool = True,
        recall: torch.Tensor | None = None,
        writes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        """As DeltaMemory.forward: hidden [batch, tokens, hidden_size]; state None for an empty memory; with write
        False only reads; recall asks what each hidden state's query reads right after its chunk's write; writes
        [batch, tokens] bool limits the writing to its True tokens."""
        if recall is not None and not write:
            raise ValueError("recall checks a write, and this pass writes nothing: pass write=True")
        q, k, v = self._queries_keys_values(hidden)
        if state is None:
            state = self.empty(hidden.shape[0])
        if not write:
            return hidden + self.out(_apply(*state, q).flatten(-2)), state, None
        recall_q = None if recall is None else self._queries_keys_values(recall)[0]
        beta = torch.sigmoid(self.beta(self.norm(hidden)))
        if writes is not None:
            beta = beta * writes[..., None]
        rate = self.log_input_rate.exp()
        reads, recalls, state = network_rule(q, k, v, beta, rate, state, self.chunk, recall_q)
        recalled = None if recalls is None else self.out(recalls.flatten(-2))
        return hidden + self.out(reads.flatten(-2)), state, recalled

    def read(self, hidden: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """What the memory holds under each token's query, through the output projection; writes nothing."""
        return self.out(_apply(*state, self._queries_keys_values(hidden)[0]).flatten(-2))

    def _queries_keys_values(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self.project(self.norm(hidden)).unflatten(-1, (self.heads, -1)).split(self.splits, -1)
        return F.normalize(F.silu(q), dim=-1), F.normalize(F.silu(k), dim=-1), v
