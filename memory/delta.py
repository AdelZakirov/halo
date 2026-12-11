"""A fast-weight memory that a layer writes in one forward pass and reads in a later one. Its state is one matrix per
head, carried between passes: each token writes S <- S + beta (v - S k) k^T, which replaces what an earlier write stored
under the same key (a zero value erases it), then reads S q. Schlag, Irie and Schmidhuber (2021) name the rule; DeltaNet
(Yang et al., 2024) runs it as an attention layer."""

import torch
import torch.nn.functional as F
from torch import nn

from memory.slots import VectorRead

GATE_OPEN_BIAS = 2.0  # sigmoid 0.88: a gated memory's read and the adapters it gates start mostly on


def delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None = None,
    recall_q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """The delta rule. q, k: [batch, tokens, heads, key_dim] of unit norm; v: [batch, tokens, heads, value_dim]; beta:
    [batch, tokens, heads] in [0, 1]; state: [batch, heads, value_dim, key_dim], zeros when None; recall_q: more
    queries of q's shape. Token t writes before it reads. Returns the reads of q and of recall_q (None without it),
    each [batch, tokens, heads, value_dim] in q's dtype, and the state after the last token. On a GPU it runs
    flash-linear-attention's chunked kernel, which takes q, k and v in bf16 and returns an fp32 state; elsewhere the
    token loop, in the inputs' dtype."""
    batch, tokens, heads, key_dim = k.shape
    if state is None:
        state = k.new_zeros(batch, heads, v.shape[-1], key_dim)
    if q.is_cuda:
        return _chunked_delta_rule(q, k, v, beta, state, recall_q)
    reads, recalls = [], []
    for t in range(tokens):
        key = k[:, t]
        error = v[:, t] - torch.einsum("bhvk,bhk->bhv", state, key)
        state = state + beta[:, t, :, None, None] * torch.einsum("bhv,bhk->bhvk", error, key)
        reads.append(torch.einsum("bhvk,bhk->bhv", state, q[:, t]))
        if recall_q is not None:
            recalls.append(torch.einsum("bhvk,bhk->bhv", state, recall_q[:, t]))
    return torch.stack(reads, dim=1), torch.stack(recalls, dim=1) if recalls else None, state


def _chunked_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    recall_q: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    # flash-linear-attention ships only in the Halo image, not on a CPU host that runs the token loop.
    from fla.ops.delta_rule import chunk_delta_rule  # noqa: PLC0415

    # FLA keeps the state as [batch, heads, key_dim, value_dim] and scales the reads by 1/sqrt(key_dim) unless told.
    initial = state.transpose(-1, -2).float()
    k, v, beta = (x.to(torch.bfloat16) for x in (k, v, beta))
    reads, final = chunk_delta_rule(
        q.to(torch.bfloat16), k, v, beta, scale=1.0, initial_state=initial, output_final_state=True
    )
    recalls = None
    if recall_q is not None:
        recalls, _ = chunk_delta_rule(recall_q.to(torch.bfloat16), k, v, beta, scale=1.0, initial_state=initial)
        recalls = recalls.to(q.dtype)
    return reads.to(q.dtype), recalls, final.transpose(-1, -2)


class LocalAttention(nn.Module):
    """Causal attention over each token's last `window` tokens, itself included, each head lowering its scores in
    proportion to distance at a learned rate. It lets a key or query carry the words just before its token, such as
    the name before a value. The output projection starts at zero."""

    def __init__(self, hidden_size: int, heads: int, head_dim: int, window: int):
        super().__init__()
        self.heads, self.head_dim, self.window = heads, head_dim, window
        self.project = nn.Linear(hidden_size, 3 * heads * head_dim, bias=False)
        self.out = nn.Linear(heads * head_dim, hidden_size, bias=False)
        nn.init.zeros_(self.out.weight)
        self.log_decay = nn.Parameter(torch.linspace(0.0, -4.0, heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, tokens, hidden_size]; returns the attention's output at each token, of x's shape."""
        batch, tokens, _ = x.shape
        q, k, v = self.project(x).view(batch, tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        position = torch.arange(tokens, device=x.device)
        distance = (position[:, None] - position[None]).to(x.dtype)
        bias = -self.log_decay.exp()[:, None, None] * distance
        bias = bias.masked_fill((distance < 0) | (distance >= self.window), float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out(out.transpose(1, 2).flatten(-2))


class DeltaMemory(nn.Module):
    """Writes every token into the memory and adds what it reads back to the hidden state. The output projection starts
    at zero, so a pretrained model it is inserted into computes what it did before training. With key_shift a token
    writes its value under a key from the token before it, so what is stored is what came after a context, and a
    later read with a query from a like context finds it without knowing the value. With tie_query_key one projection
    makes both a token's query and its key, so like contexts write and read under like keys before any training. With
    context_window the queries, keys and values come from each token's hidden state plus a LocalAttention over its last
    context_window tokens. With gated each token's read is scaled by a learned gate in (0, 1) of its hidden state and of
    how much each head's read holds (gate_of), which memory.adapter_gate also applies to the model's LoRA deltas. With
    read_vectors it also reads a slot memory's vectors (memory.slots.VectorRead), and the gate scales both reads;
    vector_layers are the decoder layers that read them too, each with a VectorRead of its own in `layer_reads`."""

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        key_dim: int,
        value_dim: int,
        key_shift: bool = False,
        context_window: int = 0,
        tie_query_key: bool = False,
        gated: bool = False,
        read_vectors: bool = False,
        vector_layers: tuple[int, ...] = (),
    ):
        super().__init__()
        if vector_layers and not read_vectors:
            raise ValueError(
                "vector_layers read a slot memory's vectors, and this memory reads none: set read_vectors"
            )
        self.heads, self.key_dim, self.value_dim, self.key_shift = heads, key_dim, value_dim, key_shift
        self.tie_query_key = tie_query_key
        self.context = LocalAttention(hidden_size, heads, 64, context_window) if context_window else None
        self.norm = nn.RMSNorm(hidden_size)
        self.splits = [key_dim] * (1 if tie_query_key else 2) + [value_dim]
        self.project = nn.Linear(hidden_size, heads * sum(self.splits), bias=False)
        self.beta = nn.Linear(hidden_size, heads)
        self.out = nn.Linear(heads * value_dim, hidden_size, bias=False)
        nn.init.zeros_(self.out.weight)
        self.vector_read = VectorRead(hidden_size, heads, value_dim) if read_vectors else None
        self.layer_reads = nn.ModuleDict({str(index): VectorRead(hidden_size, heads, value_dim)
                                          for index in vector_layers})  # fmt: skip
        self.gate = self.found = None
        self.held_open = False  # hold_gate_open()
        if gated:
            self.gate = nn.Linear(hidden_size, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, GATE_OPEN_BIAS)
            self.found = nn.Linear(heads, 1, bias=False)
            nn.init.zeros_(self.found.weight)

    def forward(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None = None,
        write: bool = True,
        recall: torch.Tensor | None = None,
        writes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """hidden: [batch, tokens, hidden_size]; state: the one an earlier pass returned, or None for an empty memory.
        With write False the pass only reads, and returns the state it was given. recall, hidden states of hidden's
        shape, asks what the memory holds under each one's query right after the same token's write; the reads come
        back through the output projection, [batch, tokens, hidden_size], for a loss on what was written. writes,
        [batch, tokens] bool, limits the writing to its True tokens (padding writes nothing); the rest only read."""
        if recall is not None and not write:
            raise ValueError("recall checks a write, and this pass writes nothing: pass write=True")
        if not write:
            if state is None:
                state = hidden.new_zeros(hidden.shape[0], self.heads, self.value_dim, self.key_dim)
            reads = self.read_heads(hidden, state)
            return self.add_read(hidden, reads, self.gate_of(hidden, reads)), state, None
        reads, state, recalls = self.write(hidden, state, recall, writes)
        recalled = None if recalls is None else self.out(recalls.flatten(-2))
        return self.add_read(hidden, reads, self.gate_of(hidden, reads)), state, recalled

    def write(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor | None = None,
        recall: torch.Tensor | None = None,
        writes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Writes hidden's tokens (all, or writes' True ones) into state (None: empty) and reads each token's query
        right after its write. Returns the reads per head before the output projection, [batch, tokens, heads,
        value_dim], the state after the last token, and the reads under recall's queries (None without recall)."""
        q, k, v = self._queries_keys_values(hidden)
        if state is None:
            state = q.new_zeros(q.shape[0], self.heads, self.value_dim, self.key_dim)
        k = self._shift(k)
        recall_q = None if recall is None else self._queries_keys_values(recall)[0]
        beta = torch.sigmoid(self.beta(self.norm(hidden)))
        if writes is not None:
            beta = beta * writes[..., None]
        reads, recalls, state = delta_rule(q, k, v, beta, state, recall_q)
        return reads, state, recalls

    def hold_gate_open(self) -> None:
        """Holds a gated memory's gate at 1 on every token and freezes the gate's weights, so that the adapters and
        reads train as a gated model runs with its gate open, and a later run can train the gate alone."""
        if self.gate is None:
            raise ValueError("hold_gate_open holds a gated memory's gate, and this memory has none: build it gated")
        self.held_open = True
        for param in (*self.gate.parameters(), *self.found.parameters()):
            param.requires_grad_(False)

    def gate_of(self, hidden: torch.Tensor, reads: torch.Tensor | None) -> torch.Tensor | None:
        """Each token's gate in (0, 1), [batch, tokens], from its hidden state and from the norm of each head's read
        (reads per head before the output projection; None where the memory was not read); None for an ungated
        memory, and 1 on every token for a held-open one (hold_gate_open). The norm tells how much the memory holds
        under the token's query."""
        if self.gate is None:
            return None
        if self.held_open:
            return hidden.new_ones(hidden.shape[:-1])
        logit = self.gate(self.norm(hidden))
        if reads is not None:
            logit = logit + self.found(torch.log1p(reads.detach().float().norm(dim=-1)))
        return torch.sigmoid(logit).squeeze(-1)

    def add_read(
        self,
        hidden: torch.Tensor,
        reads: torch.Tensor,
        gate: torch.Tensor | None,
        vectors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """hidden plus the reads per head through the output projection and, given a slot memory's vectors [batch,
        count, hidden_size], what each token reads of them, each token's sum scaled by its gate if any."""
        read = self.out(reads.flatten(-2))
        if vectors is not None:
            if self.vector_read is None:
                raise ValueError("this memory reads no vectors: build it with read_vectors")
            read = read + self.vector_read(hidden, vectors)
        return hidden + (read if gate is None else gate[..., None] * read)

    def read_heads(self, hidden: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """What the memory holds under each token's query, per head and before the output projection: [batch, tokens,
        heads, value_dim]. It writes nothing."""
        return torch.einsum("bhvk,bthk->bthv", state, self.queries(hidden))

    def read(self, hidden: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """What the memory holds under each token's query, through the output projection and before any gate:
        [batch, tokens, hidden_size]. It writes nothing."""
        return self.out(self.read_heads(hidden, state).flatten(-2))

    def look_up(self, queries: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """What each state holds under its query, through the output projection. queries: [n, heads, key_dim];
        states: [n, heads, value_dim, key_dim]; returns [n, hidden_size]."""
        return self.out(torch.einsum("nhvk,nhk->nhv", states, queries).flatten(-2))

    def queries(self, hidden: torch.Tensor) -> torch.Tensor:
        """The query each token reads with: [batch, tokens, heads, key_dim], unit norm."""
        return self._queries_keys_values(hidden)[0]

    def keys(self, hidden: torch.Tensor) -> torch.Tensor:
        """The key each token writes its value under: [batch, tokens, heads, key_dim], unit norm (with key_shift the
        key of the token before it, and zero for the first token)."""
        return self._shift(self._queries_keys_values(hidden)[1])

    def _shift(self, k: torch.Tensor) -> torch.Tensor:
        return F.pad(k, (0, 0, 0, 0, 1, 0))[:, :-1] if self.key_shift else k

    def _queries_keys_values(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.norm(hidden)
        if self.context is not None:
            x = x + self.context(x)
        *qk, v = self.project(x).unflatten(-1, (self.heads, -1)).split(self.splits, -1)
        # SiLU before the norm, as DeltaNet's: keys that overlap mostly positively make an untrained read a positive
        # mix of the stored values, so the first gradients see the right value in it.
        if self.tie_query_key:
            q = k = F.normalize(F.silu(qk[0]), dim=-1)
        else:
            q, k = (F.normalize(F.silu(x), dim=-1) for x in qk)
        return q, k, v


def warm_delta_rule(memory: DeltaMemory) -> None:
    """Compiles the kernels a training step's write launches (the write with its recall, a state that gets a
    gradient, and the backward of both) on a short random input, so no step compiles one; drops the gradients it
    leaves on the memory. A memory off the GPU runs the token loop and has nothing to compile."""
    device = next(memory.parameters()).device
    if device.type != "cuda":
        return
    hidden = torch.randn(1, 64, memory.project.in_features, device=device, requires_grad=True)
    writes = torch.ones(1, 64, dtype=torch.bool, device=device)
    # A piece written after another (write_chunk_words) starts from a state that gets a gradient.
    shape = (1, memory.heads, memory.value_dim, memory.key_dim)
    for initial in (None, torch.zeros(shape, device=device, requires_grad=True)):
        out, state, recalled = memory(hidden, initial, recall=hidden, writes=writes)
        (out.sum() + state.sum() + recalled.sum()).backward()
    memory.zero_grad(set_to_none=True)
