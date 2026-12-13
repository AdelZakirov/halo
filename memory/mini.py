"""The delta-rule memory (memory/delta.py) inside Inkling-2-Mini, on memory.people episodes. The first session, one
user message holding the notes, writes the memory at the output of one decoder layer; the second, one short
conversation per question, starts empty, reads the memory and is trained on the answer. In the loop (layers 6-17 run
three times) the memory reads on every pass and writes on the last. Mode `none` gives the second session an empty
memory, `context` has no memory and puts the notes before the question in one message, `slots` keeps the memory as
vectors the second session reads with its own attention (memory/slots.py), and `hybrid` keeps both. The answers are
trained on their tokens or, with answer_target teacher, toward the base model that reads the notes in context.
memory/train.py trains it with Halo's trainer; memory/answer.py answers by generation.
"""

import json
import logging
import math
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from halo.distributed.expert_parallel.moe_layer.expert_lora import disable_expert_adapters
from memory.adapter_gate import AdapterGate
from memory.chat import Batch, build_batch
from memory.delta import DeltaMemory
from memory.mlp_adapter import MLPAdapter
from memory.people import build_episode
from memory.replicas import ReplicaGroup
from memory.self_study import STUDY_KIND
from memory.slots import SlotMemory, VectorRead, insert_fill, insert_vectors

logger = logging.getLogger(__name__)

MODEL = "thinkingmachines/Inkling-2-Mini"
EVAL_SEED = 12345
PARTS = ("matrix", "slots")  # a hybrid memory's two parts, either of which an evaluation can leave out
# The settings a saved memory's weights hold to.
MEMORY_SHAPE = (
    "memory_mode",
    "memory_layer",
    "memory_slots",
    "memory_heads",
    "key_dim",
    "value_dim",
    "key_shift",
    "tie_query_key",
    "context_window",
    "gated",
    "slot_reading",
    "vector_layers",
)


@dataclass
class MemoryArguments:
    """The memory, its checks and its episodes; the model, LoRA and optimizer settings are Halo's own fields."""

    memory_mode: Literal["memory", "none", "context", "slots", "hybrid"] = field(
        default="memory",
        metadata={
            "help": "memory: notes written to the memory; none: an empty memory; context: notes in the message; "
            "slots: notes written to vectors that the second session reads as input embeddings; hybrid: both, the "
            "memory layer reading its notes' matrix and the second session reading the vectors"
        },
    )
    memory_slots: int = field(
        default=64, metadata={"help": "with memory_mode slots or hybrid, the vectors of the memory"}
    )
    slot_reading: Literal["input", "memory_layer"] = field(
        default="input",
        metadata={
            "help": "how a hybrid memory's second session reads the vectors: input, as input embeddings before the "
            "first user message's content; memory_layer, with an attention of the memory layer's own over them "
            "(memory.slots.VectorRead), added to the matrix's read and scaled by the same gate, so a closed gate "
            "leaves the model as it was"
        },
    )
    vector_layers: str = field(
        default="",
        metadata={
            "help": "with slot_reading memory_layer, comma-separated decoder layers that also read the vectors, each "
            "with a VectorRead of its own on its output, scaled by the gate of the memory layer's latest call in the "
            "forward; a layer before the memory layer reads them only on loop passes after the memory layer's first"
        },
    )
    memory_layer: int = field(default=11, metadata={"help": "the decoder layer whose output the memory joins"})
    answer_form: Literal["short", "named"] = field(
        default="short", metadata={"help": "the value alone, or after the person and attribute"}
    )
    answer_target: Literal["labels", "teacher", "teacher_for_study"] = field(
        default="labels",
        metadata={
            "help": "labels: cross-entropy on each answer's tokens; teacher: the KL divergence from the base model, "
            "adapters off, that reads the episode's notes before the question in one message (mode context), at "
            "the same answer tokens, so the run learns to answer as a reader of the notes would; teacher_for_study: "
            "teacher on the self-study questions (memory.self_study), labels on the rest, the two losses summed"
        },
    )
    facts: int = field(default=16, metadata={"help": "facts stated in each episode's notes"})
    memory_heads: int = 8
    key_dim: int = 128
    value_dim: int = 128
    key_shift: bool = field(
        default=False, metadata={"help": "write each token's value under a key from the token before it"}
    )
    tie_query_key: bool = field(
        default=False, metadata={"help": "make each token's query and key with one projection, not two"}
    )
    echo: bool = field(
        default=False,
        metadata={
            "help": "write the notes from a second copy right after them (memory.chat.first_session), so that the token "
            "before each value has seen the whole notes, a name that follows the value included; modes memory and "
            "hybrid"
        },
    )
    write_chunk_words: int = field(
        default=0,
        metadata={
            "help": "cut each first session into pieces of at most this many words, at paragraph breaks where it can "
            "(memory.long_episodes.piece_spans), written one after another into one memory, so that a text too long for "
            "one forward is written whole; a slot memory's vectors are rewritten by each piece, which reads the "
            "vectors the pieces before it wrote; an answer teacher still reads the whole notes in one message; 0: one "
            "piece"
        },
    )
    write_grad_chunks: int = field(
        default=0,
        metadata={
            "help": "with write_chunk_words, the pieces at the end of each first session whose writes get a gradient; "
            "a forward over pieces where no episode has one of its last write_grad_chunks runs without one, to save "
            "memory; 0: every piece"
        },
    )
    eval_chunk_words: int = field(
        default=-1,
        metadata={
            "help": "the words of the pieces the evaluation writes first sessions in; -1: write_chunk_words, 0: whole, "
            "as a no-grad pass holds texts longer than a training backward does"
        },
    )
    sharp_read: float = field(
        default=0.0,
        metadata={
            "help": "each question's query is first replaced by a softmax mix of the keys the notes wrote, every "
            "piece's (join_banks, sharpen_queries), at this temperature on their mean cosine over heads, and the "
            "memory is read under that mix, in training and evaluation; 0: the plain read"
        },
    )
    sharp_read_floor: float | None = field(
        default=None,
        metadata={
            "help": "with sharp_read, the query itself joins the mix as one more choice scored this mean cosine, so "
            "that a question no written key matches better reads as plainly as before (sharpen_queries); unset: "
            "every query moves to the written keys"
        },
    )
    sharp_read_keys: Literal["written", "facts"] = field(
        default="written",
        metadata={
            "help": "the keys sharp_read mixes: every written token's, each weighted by its write strength, or only "
            "those of the stored values (the match check's candidates)"
        },
    )
    context_window: int = field(
        default=0,
        metadata={"help": "tokens a local attention lets each of the memory's queries and keys see back to; 0: none"},
    )
    gated: bool = field(
        default=False,
        metadata={
            "help": "scale each token's memory read and every LoRA delta after the memory layer by a learned gate of "
            "the token's hidden state there (memory.adapter_gate), so that a closed gate runs the base model"
        },
    )
    open_adapters_before_memory: bool = field(
        default=False,
        metadata={
            "help": "with gated, leave the LoRA deltas before the memory layer's first call whole on every token "
            "instead of off; Mini's layers below the loop run only then, so off they never adapt"
        },
    )
    hard_adapter_gate: bool = field(
        default=False,
        metadata={
            "help": "with gated, scale the LoRA deltas by the gate rounded to 0 or 1 (the read keeps the gate itself), "
            "so a closed gate runs exactly the base weights and sends the adapters no gradient for Adam to scale up"
        },
    )
    gate_held_open: bool = field(
        default=False,
        metadata={
            "help": "with gated, hold the gate at 1 on every token and leave its weights untrained: the adapters and "
            "reads train as the gated model runs with its gate open, the adapters before the memory layer as gated "
            "sets them, and a later run starting from this one trains the gate alone"
        },
    )
    gate_open_on_notes: bool = field(
        default=False,
        metadata={
            "help": "with gated, hold the gate at 1 while the first session writes its notes, so that the gate decides "
            "only in the second session and an ordinary-looking note is written as the open-gate model writes it"
        },
    )
    train_only_gate: bool = field(
        default=False,
        metadata={
            "help": "with gated, train the gate's weights alone at memory_learning_rate, every other weight as "
            "init_adapters and init_memory left it: the second run after a gate_held_open one"
        },
    )
    gate_loss: float = field(
        default=0.0,
        metadata={"help": "weight of a loss that wants the gate closed on the ordinary conversations' tokens"},
    )
    gate_open_loss: float = field(
        default=0.0,
        metadata={
            "help": "weight of a loss that wants the gate open at the positions that predict a memory answer's "
            "tokens; without it only the memory's read opens the gate, and that read is zero before training"
        },
    )
    gate_samples: int = field(
        default=0,
        metadata={
            "help": "with train_only_gate and hard_adapter_gate, train the gate as a policy (GRPO without generation): "
            "each question is asked this many times in one forward, each copy's adapters taking a draw of 0 or 1 at "
            "every token with the gate as the chance of 1, rewarded by its answer's log-likelihood less "
            "gate_open_cost times its share of open tokens, against the mean of its copies; with gate_text_cost the "
            "ordinary conversations too, each rewarded by its own replies' log-likelihood"
        },
    )
    gate_open_cost: float = field(
        default=0.0,
        metadata={"help": "with gate_samples, the reward a copy loses for opening every token of its question"},
    )
    gate_text_cost: float = field(
        default=-1.0,
        metadata={
            "help": "with gate_samples and 0 or more, also draw the gate on the ordinary conversations, each asked "
            "gate_samples times and rewarded by its replies' log-likelihood less this times its share of open tokens: "
            "the gate opens on ordinary text only where the adapters predict it better by this much a token; "
            "below 0 (the default) the conversations are not drawn"
        },
    )
    gate_policy_loss: float = field(
        default=1.0, metadata={"help": "weight of the gate's policy loss under gate_samples"}
    )
    memory_learning_rate: float = field(default=1e-3, metadata={"help": "the memory layer's own learning rate"})
    init_adapters: str = field(
        default="",
        metadata={
            "help": "a finished run's output directory whose LoRA adapters, saved unmerged, this run starts from "
            "(halo.checkpoint.parallel.adapters.restore_adapters), its LoRA settings the same as this run's"
        },
    )
    init_memory: str = field(
        default="",
        metadata={
            "help": "a finished run's memory.pt to start the memory from, its settings the same as this run's; with "
            "model_name_or_path set to that run's saved model, the run goes on from where it ended"
        },
    )
    write_loss: float = 1.0
    write_check: Literal["immediate", "final", "both"] = field(
        default="both",
        metadata={
            "help": "read right after each value token's write and want that token, or read the state the notes "
            "leave and want what stands there (the fact's latest value, unknown once retracted), or the sum"
        },
    )
    read_check: float = field(
        default=0.0,
        metadata={"help": "weight of a loss on the memory's read at each answer token, decoded as that token"},
    )
    match_loss: float = field(
        default=0.0,
        metadata={
            "help": "weight of a contrastive loss that wants each question's query nearest the key its fact's last "
            "note wrote its value under, among the keys of the episode's other stored values"
        },
    )
    match_temperature: float = 0.1
    chat_loss: float = field(
        default=1.0,
        metadata={
            "help": "weight of the loss on the replies of the ordinary conversations asked in second sessions "
            "(memory.chats), kept apart from the answer loss so that long replies do not outweigh short answers"
        },
    )
    policy_loss: float = field(
        default=1.0,
        metadata={
            "help": "weight of the clipped policy loss on the sampled replies of memory.rollouts episodes (offline "
            "GRPO); the answer loss still trains their questions' answers"
        },
    )
    policy_clip: float = field(
        default=0.2,
        metadata={"help": "how far a sampled token's probability ratio may move before its gradient stops"},
    )
    memory_bf16: bool = field(
        default=False,
        metadata={
            "help": "run the memory's matrix products in bf16 under autocast, its weights and the residual sum kept in "
            "fp32; off, they run in fp32, which the pinned fp32 matmul precision keeps off the tensor cores"
        },
    )
    memory_optimizer: Literal["adamw", "muon"] = field(
        default="adamw",
        metadata={
            "help": "what steps the memory's matrices (2D, both sides above 1): adamw, the memory's group in the run's "
            "optimizer; muon, torch.optim.Muon at the group's scheduled learning rate, its update scaled to AdamW's "
            "RMS (memory.train.MemoryMuon); the memory's other parameters stay in the group either way"
        },
    )
    ema_decay: float = field(
        default=0.0,
        metadata={
            "help": "decay of an exponential moving average of the trained weights, kept in fp32 and moved after every "
            "optimizer step, scored beside them at every evaluation as ema/<score> and saved to <output_dir>-ema; 0 "
            "keeps none"
        },
    )
    eval_episodes: int = field(default=64, metadata={"help": "eval-split episodes scored at every evaluation"})
    eval_records: str = field(
        default="",
        metadata={"help": "a jsonl of episodes (memory.passages), or several comma-separated, whose first "
                  "eval_episodes are scored in place of memory.people episodes"},
    )  # fmt: skip
    eval_every: int = field(default=250, metadata={"help": "optimizer steps between evaluations"})
    group_by_task: bool = field(
        default=False,
        metadata={
            "help": "fill each micro-batch with episodes of one task, memory.people facts or memory.self_study texts "
            "(memory.replicas.TaskBlockSampler), so that a short fact episode is not padded to a long study text"
        },
    )
    replicas: int = field(
        default=1, metadata={"help": "processes, one per GPU, that train this run together; memory.replicas sets it"}
    )
    replica_rank: int = field(default=0, metadata={"help": "this process among the replicas; memory.replicas sets it"})
    replica_port: int = field(
        default=0, metadata={"help": "the port of the replicas' store on 127.0.0.1; memory.replicas sets it"}
    )


class _LayerStandIn(nn.Module):
    """Stands in the model's layer list in place of `layer`, outside the layer's gradient checkpoint; with `bf16` what
    it adds runs its matrix products in bf16 under autocast (compute())."""

    bf16 = False

    def compute(self, device: torch.device):
        return torch.autocast(device.type, dtype=torch.bfloat16) if self.bf16 else nullcontext()

    def __getattr__(self, name: str):
        # The text model reads attention_type and is_block_boundary off each of its layers.
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "layer":
                raise
            return getattr(self.layer, name)


def sharpen_queries(
    queries: torch.Tensor,
    keys: torch.Tensor,
    log_weights: torch.Tensor,
    rows: torch.Tensor,
    temperature: float,
    floor: float | None = None,
) -> torch.Tensor:
    """queries [batch, tokens, heads, key_dim], each moved to the mix of its episode's written keys keys[rows[b]]
    ([episodes, written, heads, key_dim]) under a softmax at `temperature` on their mean cosine over heads plus
    log_weights [episodes, written] (-inf: not a candidate). Without a floor the mix is renormalized per head; with
    one the query itself joins the softmax as one more choice scored `floor`, so that a query no written key matches
    better keeps itself and reads as plainly as before, a weak read where nothing was written under it. A row with no
    candidate keeps its queries. A delta memory read under a written key returns what is stored there, not a blend of
    every stored value."""
    sharpened = []
    for query, episode in zip(queries.float(), rows.tolist(), strict=True):
        weights = log_weights[episode]
        if not torch.isfinite(weights).any():
            sharpened.append(query)
            continue
        key = keys[episode].float()
        logits = temperature * torch.einsum("thk,shk->ts", query, key) / query.shape[1] + weights
        if floor is None:
            mix = torch.softmax(logits, dim=-1)
            sharpened.append(F.normalize(torch.einsum("ts,shk->thk", mix, key), dim=-1))
            continue
        mix = torch.softmax(torch.cat([logits, logits.new_full((len(logits), 1), temperature * floor)], -1), dim=-1)
        sharpened.append(torch.einsum("ts,shk->thk", mix[:, :-1], key) + mix[:, -1:, None] * query)
    return torch.stack(sharpened).to(queries.dtype)


def join_banks(
    pieces: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], episodes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each episode's written keys and log write strengths, in writing order, from the pieces of notes it was written
    in: each piece (rows [n] its episodes, keys [n, tokens, heads, key_dim], log_weights [n, tokens]). Tokens that
    wrote nothing (-inf) are dropped. Returns keys [episodes, longest, heads, key_dim] and log weights [episodes,
    longest], -inf past an episode's own tokens."""
    kept = [[] for _ in range(episodes)]
    for rows, keys, log_weights in pieces:
        for row, episode in enumerate(rows.tolist()):
            written = torch.isfinite(log_weights[row])
            kept[episode].append((keys[row][written], log_weights[row][written]))
    lengths = [sum(len(weights) for _, weights in parts) for parts in kept]
    sample = pieces[0][1]
    keys = sample.new_zeros(episodes, max(max(lengths), 1), *sample.shape[2:])
    log_weights = sample.new_full(keys.shape[:2], float("-inf"))
    for episode, parts in enumerate(kept):
        if parts:
            keys[episode, : lengths[episode]] = torch.cat([part for part, _ in parts])
            log_weights[episode, : lengths[episode]] = torch.cat([weights for _, weights in parts])
    return keys, log_weights


class MemoryLayer(_LayerStandIn):
    """A decoder layer followed by a DeltaMemory on its output. It stands in the model's layer list in place of the
    layer, outside the layer's gradient checkpoint, so a recompute in the backward never runs the memory again.
    begin() sets what the next forward does: with `writes` it writes on the layer's last call of the forward (the last
    pass of the loop), else it only reads, from the state begin() was given or from the state as it is written. While
    it only reads, a memory with a context window sees, on each pass, the hidden states of the tokens an earlier forward
    since begin() gave it, so that generation one token at a time reads as a forward over the whole text does. A gated
    memory hands each call's gate to `adapter_gate` and scales its read by it. A memory that reads vectors reads those
    begin() was given on every call that reads, with the matrix's read."""

    def __init__(
        self,
        layer: nn.Module,
        memory: DeltaMemory,
        calls: int,
        adapter_gate: AdapterGate | None = None,
        echo: bool = False,
        chunk_words: int = 0,
    ):
        super().__init__()
        if (memory.gate is None) != (adapter_gate is None):
            raise ValueError("A gated memory needs the AdapterGate it opens, and an ungated one takes none.")
        self.layer, self.memory, self.calls, self.adapter_gate = layer, memory, calls, adapter_gate
        self.echo = echo  # the notes it learned to write come twice, and the second copy writes
        self.chunk_words = chunk_words  # the words of the pieces it learned to write notes in, 0 for whole notes
        self.notes_open = False  # install_memory
        self.sharp_read, self.sharp_read_floor = 0.0, None  # MemoryArguments.sharp_read, sharp_read_floor
        self.begin(None)

    def start_forward(self, *_) -> None:
        """Forgets the gate of the forward before: a forward's VectorLayers read nothing before this layer's first
        call."""
        self.called, self.latest_gate = False, None

    def vector_input(self) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """The vectors begin() gave and the gate of this layer's latest call in the forward under way (None ungated),
        or None before its first call or without vectors."""
        if self.vectors is None or not self.called:
            return None
        return self.vectors, self.latest_gate

    def begin(
        self,
        state: torch.Tensor | None,
        writes: torch.Tensor | None = None,
        recall_at: tuple[torch.Tensor, torch.Tensor] | None = None,
        read_at: tuple[torch.Tensor, torch.Tensor] | None = None,
        key_at: tuple[torch.Tensor, torch.Tensor] | None = None,
        query_at: tuple[torch.Tensor, torch.Tensor] | None = None,
        keep_gates: bool = False,
        vectors: torch.Tensor | None = None,
        keep_bank: bool = False,
        bank: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float | None] | None = None,
    ) -> None:
        """writes: [batch, tokens] bool, the tokens that write. recall_at: (rows, positions) whose write the next
        forward checks, reading under the query of the token before each position right after that position's
        write (`recalled_now`) and keeping that query (`recall_queries`) for a read of the state the notes leave.
        read_at: (rows, positions)
        whose read of `state` on the last call the next forward keeps (`recalled_read`). key_at and query_at: (rows,
        positions) whose write key (`stored_keys`) and last-call read query (`queries`) the next forward keeps.
        keep_gates: keep each call's gate [batch, tokens] of a gated memory, with its gradient, in `gates`, and while
        its adapter gate draws, the draw the adapters took in `draws`. vectors:
        [batch, count, hidden], a slot memory's vectors the calls that only read also read. keep_bank: a forward
        that writes keeps each token's key and log write strength (-inf where it writes nothing) in `bank_written`.
        bank: (keys, log_weights, rows, temperature, floor), which the reads' queries are sharpened by
        (sharpen_queries)."""
        self.vectors, self.keep_bank, self.bank = vectors, keep_bank, bank
        self.bank_written = None
        self.start_forward()
        self.state, self.writes, self.recall_at, self.read_at = state, writes, recall_at, read_at
        self.key_at, self.query_at = key_at, query_at
        self.gates = [] if keep_gates else None
        self.draws = [] if keep_gates else None
        self.seen, self.written, self.recent = 0, state, [None] * self.calls
        self.recalled_now = self.recall_queries = self.recalled_read = self.stored_keys = self.queries = None

    def sharpening(
        self, bank: tuple[torch.Tensor, torch.Tensor] | None, rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float | None] | None:
        """begin's `bank` for reads under a written bank (keys, log_weights; join_banks), each batch row reading its
        episode's in `rows`: None without a bank or without a sharp read."""
        if bank is None or self.sharp_read <= 0:
            return None
        return (*bank, rows, self.sharp_read, self.sharp_read_floor)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        output = self.layer(*args, **kwargs)
        with self.compute(output.device):
            return self._join(output)

    def _join(self, output: torch.Tensor) -> torch.Tensor:
        self.seen += 1
        hidden = output.float()
        if self.writes is None or self.seen < self.calls:
            if self.state is None and self.vectors is None:
                self._open(hidden, None)
                return output
            reads = self._read(hidden)
            if self.seen == self.calls:
                if self.read_at is not None:
                    self.recalled_read = self.memory.out(reads[self.read_at].flatten(-2))
                if self.query_at is not None:
                    self.queries = self.memory.queries(hidden)[self.query_at]
            return self.memory.add_read(hidden, reads, self._open(hidden, reads), self.vectors).to(output.dtype)
        recall = None if self.recall_at is None else F.pad(hidden, (0, 0, 1, 0))[:, :-1]
        reads, self.written, recalls = self.memory.write(hidden, self.state, recall=recall, writes=self.writes)
        if self.recall_at is not None:
            rows, positions = self.recall_at
            self.recalled_now = self.memory.out(recalls[rows, positions].flatten(-2))
            self.recall_queries = self.memory.queries(hidden)[rows, positions - 1]
        if self.key_at is not None:
            self.stored_keys = self.memory.keys(hidden)[self.key_at]
        if self.keep_bank:
            # The log of the mean write strength over heads, computed in log space so that its gradient stays finite.
            log_strength = F.logsigmoid(self.memory.beta(self.memory.norm(hidden))).logsumexp(-1)
            log_strength = log_strength - math.log(self.memory.heads)
            if self.writes is not None:
                log_strength = log_strength.masked_fill(~self.writes.bool(), float("-inf"))
            self.bank_written = (self.memory.keys(hidden), log_strength)
        return self.memory.add_read(hidden, reads, self._open(hidden, reads)).to(output.dtype)

    def _open(self, hidden: torch.Tensor, reads: torch.Tensor | None) -> torch.Tensor | None:
        """The gate of a gated memory for this call, handed to the adapters and kept when asked; None ungated, and 1
        on every token in a forward that writes when notes_open."""
        gate = self.memory.gate_of(hidden, reads)
        if gate is not None and self.notes_open and self.writes is not None:
            gate = torch.ones_like(gate)
        self.called, self.latest_gate = True, gate
        if gate is not None:
            self.adapter_gate.set(gate)
            if self.gates is not None:
                self.gates.append(gate)
                if self.adapter_gate.drawn:
                    self.draws.append(self.adapter_gate.current)
        return gate

    def _read(self, hidden: torch.Tensor) -> torch.Tensor:
        state = self.state
        if state is None:  # vectors alone, the matrix left empty
            memory = self.memory
            state = hidden.new_zeros(hidden.shape[0], memory.heads, memory.value_dim, memory.key_dim)
        whole = hidden
        if self.memory.context is not None:
            index = (self.seen - 1) % self.calls
            recent = self.recent[index]
            whole = hidden if recent is None else torch.cat([recent, hidden], 1)
            self.recent[index] = whole[:, -self.memory.context.window :]
        if self.bank is None:
            reads = self.memory.read_heads(whole, state)
        else:
            queries = sharpen_queries(self.memory.queries(whole), *self.bank)
            reads = torch.einsum("bhvk,bthk->bthv", state, queries)
        return reads[:, whole.shape[1] - hidden.shape[1] :]


class VectorLayer(_LayerStandIn):
    """A decoder layer whose output also reads a slot memory's vectors with its VectorRead, scaled by the gate,
    both as `source` (MemoryLayer.vector_input) gives them at each call; with none it is the layer."""

    def __init__(self, layer: nn.Module, read: VectorRead, source: Callable[[], tuple | None]):
        super().__init__()
        self.layer, self.read, self.source = layer, read, source

    def forward(self, *args, **kwargs) -> torch.Tensor:
        output = self.layer(*args, **kwargs)
        given = self.source()
        if given is None:
            return output
        vectors, gate = given
        hidden = output.float()
        with self.compute(output.device):
            read = self.read(hidden, vectors)
        return (hidden + (read if gate is None else gate[..., None] * read)).to(output.dtype)


def text_model(model: nn.Module) -> nn.Module:
    for module in model.modules():
        if isinstance(getattr(module, "layers", None), nn.ModuleList) and hasattr(module.config, "loop_num_passes"):
            return module
    raise ValueError("the model has no looped text model")


def install_mlp_adapters(model: nn.Module, rank: int) -> nn.ModuleList:
    """Puts an MLPAdapter of `rank` around the MLP block of every decoder layer of the model's text model, before any
    memory layer is installed, and returns the adapters' own layers (down, SiLU, up), one per decoder layer."""
    text = text_model(model)
    device = next(text.parameters()).device
    for layer in text.layers:
        if isinstance(layer, MemoryLayer):
            raise ValueError("install the MLP adapters before the memory layer, which hides its layer's mlp")
        layer.mlp = MLPAdapter(layer.mlp, text.config.hidden_size, rank).to(device)
    return nn.ModuleList(layer.mlp.adapter for layer in text.layers)


def install_memory(
    model: nn.Module,
    layer: int,
    memory: DeltaMemory,
    open_before: bool = False,
    hard: bool = False,
    echo: bool = False,
    chunk_words: int = 0,
    bf16: bool = False,
    notes_open: bool = False,
) -> MemoryLayer:
    """Puts a MemoryLayer with `memory` in place of decoder layer `layer` of the model's text model and returns it, and
    a VectorLayer in place of each decoder layer the memory's layer_reads name; a gated memory also gets an AdapterGate
    over the model's LoRA adapters (open_before and hard: see AdapterGate). bf16: the layers' compute(). notes_open:
    a gated memory's gate is 1 in a forward that writes."""
    text = text_model(model)
    config = text.config
    in_loop = config.loop_layer_index_start <= layer < config.loop_layer_index_end
    adapter_gate = None if memory.gate is None else AdapterGate(model, text, open_before, hard)
    calls = config.loop_num_passes if in_loop else 1
    wrapped = MemoryLayer(text.layers[layer], memory, calls, adapter_gate, echo, chunk_words)
    text.layers[layer] = wrapped
    text.register_forward_pre_hook(wrapped.start_forward)
    wrapped.bf16 = bf16
    wrapped.notes_open = notes_open
    for index, read in memory.layer_reads.items():
        text.layers[int(index)] = VectorLayer(text.layers[int(index)], read, wrapped.vector_input)
        text.layers[int(index)].bf16 = bf16
    return wrapped


def write_slots(
    model: nn.Module, notes: torch.Tensor, lengths: torch.Tensor, previous: torch.Tensor | None = None
) -> torch.Tensor:
    """The vectors [episodes, slots, hidden] of the SlotMemory on the model's text model that the first sessions (notes
    [episodes, tokens], each `lengths` long) write: the slots follow each episode's own tokens, and their last hidden
    states, read where the text model's final norm gives them, go through the map and the embedding norm. `previous`,
    the vectors an earlier piece of the same sessions wrote, go in between the tokens and the slots, so that the new
    vectors read both. A memory layer installed meanwhile does what its begin() set for this forward."""
    text, embed = text_model(model), model.get_input_embeddings()
    memory = text.slot_memory
    count = memory.slots.shape[0]
    slots = embed.embed_norm(memory.slots)[None].expand(len(notes), -1, -1)
    if previous is not None:
        slots = torch.cat([previous.to(slots.dtype), slots], 1)
    inputs = insert_vectors(embed(notes), lengths, slots)
    last = {}
    hook = text.norm.register_forward_hook(lambda module, args, output: last.setdefault("states", output))
    try:
        model(inputs_embeds=inputs, logits_to_keep=1)
    finally:
        hook.remove()
    states = last["states"]
    positions = lengths[:, None] + slots.shape[1] - count + torch.arange(count, device=notes.device)
    written = states.gather(1, positions[..., None].expand(-1, -1, states.shape[-1]))
    return embed.embed_norm(memory.map(written.float()))


def slot_writes(writes: torch.Tensor, count: int, rewriting: bool) -> torch.Tensor:
    """The writes mask [rows, tokens] of a piece whose forward write_slots extends by `count` slots, and by the
    vectors an earlier piece wrote when `rewriting`: those go in after each row's own tokens, so the tokens keep their
    places, and write nothing."""
    if not count:
        return writes
    return torch.cat([writes, writes.new_zeros(len(writes), count * (2 if rewriting else 1))], 1)


@contextmanager
def base_model(model: nn.Module) -> Iterator[None]:
    """Every adapter off, PEFT's and the native expert LoRA's; on leaving, each parameter trains as it did before,
    since PEFT marks the adapters it turns back on as trained."""
    trained = [param.requires_grad for param in model.parameters()]
    peft_off = model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext()
    try:
        with peft_off, disable_expert_adapters(model):
            yield
    finally:
        for param, was in zip(model.parameters(), trained, strict=True):
            param.requires_grad_(was)


def taught_rows(kinds: list[str], answer_target: str) -> torch.Tensor:
    """[questions] bool: the questions whose answers answer_target trains toward the teacher."""
    if answer_target == "teacher_for_study":
        return torch.tensor([kind == STUDY_KIND for kind in kinds], dtype=torch.bool)
    return torch.full((len(kinds),), answer_target == "teacher", dtype=torch.bool)


def teacher_loss(
    logits: torch.Tensor, targets: torch.Tensor, teacher: torch.Tensor, teacher_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean over answer tokens of KL(teacher || model), and whether the model's top token is the teacher's, given
    the model's logits [rows, kept, vocab] with their targets [rows, kept] (-100 off the answers) and the teacher's
    log-probabilities [answer tokens, vocab] at the same answer tokens in row order, whose targets are teacher_tokens.
    Raises when the two disagree on the answer tokens."""
    labelled = targets != -100
    if not torch.equal(targets[labelled], teacher_tokens):
        raise ValueError(
            f"the teacher scored {len(teacher_tokens)} answer tokens and the model {int(labelled.sum())}, or other "
            "ones: both must read the same answers, from build_batch with teacher"
        )
    model = logits[labelled].float().log_softmax(-1)
    loss = F.kl_div(model, teacher, log_target=True, reduction="batchmean")
    return loss, model.argmax(-1) == teacher.argmax(-1)


def answer_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    taught: torch.Tensor,
    teacher: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The answer loss of logits [rows, kept, vocab] with their targets [rows, kept]: the cross-entropy over the rows
    not `taught` plus teacher_loss over the taught ones, whose teacher (log-probabilities, tokens) covers those rows
    alone, each the mean over its own tokens; and teacher_loss's top-token hits, None with no taught row."""
    if not taught.any():
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100), None
    if teacher is None:
        raise ValueError("taught rows need the teacher's log-probabilities at their answer tokens")
    if taught.all():
        return teacher_loss(logits, targets, *teacher)
    loss, hits = teacher_loss(logits[taught], targets[taught], *teacher)
    labelled = targets[~taught]
    loss = loss + F.cross_entropy(logits[~taught].flatten(0, 1), labelled.flatten(), ignore_index=-100)
    return loss, hits


def policy_loss(
    logits: torch.Tensor, targets: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor, clip: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """PPO's clipped surrogate, negated and averaged over the sampled tokens, of logits [rows, kept, vocab] with their
    targets [rows, kept] (-100 off the replies), each token's log-probability at sampling time [rows, kept] and each
    row's advantage [rows]; and whether each token's ratio is past the clip."""
    labelled = targets != -100
    picked = logits.float().gather(-1, targets.clamp(min=0)[..., None]).squeeze(-1)
    ratio = (picked - logits.float().logsumexp(-1) - old_log_probs).exp()
    advantage = advantages[:, None]
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    return -surrogate[labelled].mean(), ((ratio - 1).abs() > clip)[labelled]


def gate_policy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    labels: torch.Tensor,
    gates: list[torch.Tensor],
    draws: list[torch.Tensor],
    samples: int,
    open_cost: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gate's policy-gradient loss over rows that are `samples` consecutive copies of each question or text: each
    copy's reward is its labelled tokens' (an answer's, a text's replies') mean log-likelihood (logits [rows, kept, vocab], targets [rows, kept]) less open_cost times
    the share of its tokens, up to its last answer token (labels [rows, tokens]), whose draw opened the adapters; its
    advantage is the reward less its copies' mean over their spread (GRPO's), and it scales the mean log-probability of the copy's draws
    [rows, tokens] under its gates [rows, tokens], one of each per memory call. Also each copy's open share."""
    labelled = targets != -100
    picked = logits.float().gather(-1, targets.clamp(min=0)[..., None]).squeeze(-1) - logits.float().logsumexp(-1)
    likelihood = (picked * labelled).sum(-1) / labelled.sum(-1).clamp(min=1)
    asked = (labels != -100).int().flip(-1).cummax(-1).values.flip(-1).bool()  # up to the last answer token
    gate, drawn = torch.stack(gates), torch.stack(draws)  # [calls, rows, tokens]
    counted = asked[None].expand_as(gate).float()
    tokens = counted.sum((0, 2)).clamp(min=1)
    open_share = (drawn * counted).sum((0, 2)) / tokens
    reward = (likelihood - open_cost * open_share).detach()
    groups = reward.view(-1, samples)
    advantage = ((groups - groups.mean(-1, keepdim=True)) / (groups.std(-1, keepdim=True) + 1e-2)).flatten()
    chance = torch.where(drawn.bool(), gate, 1 - gate).clamp(min=1e-6)
    log_probability = (torch.log(chance) * counted).sum((0, 2)) / tokens
    return -(advantage * log_probability).mean(), open_share.detach()


class MemoryModel:
    """A loaded Mini (a PEFT model or the bare model) with, in modes `memory`, `none` and `hybrid`, a DeltaMemory
    installed at the output of decoder layer `memory_layer`, in modes `slots` and `hybrid` a SlotMemory, and the losses
    of an episode batch. Both are submodules of the model's text model, so the model's parameters, its gradient
    clipping and its device placement cover them; `memory` is what the run trains at memory_learning_rate and saves
    to memory.pt, the one memory or, in mode hybrid, both under `matrix` and `slots`."""

    def __init__(self, model: nn.Module, args: MemoryArguments):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        text = text_model(base)
        self.model, self.mode = model, args.memory_mode
        self.norm, self.head, self.softcap = text.norm, base.lm_head, base.logit_softcap
        self.embed = base.get_input_embeddings()
        self.write_check, self.match_temperature = args.write_check, args.match_temperature
        self.answer_target = args.answer_target
        self.policy_clip = args.policy_clip
        self.write_grad_chunks = args.write_grad_chunks
        self.sharp_read_keys = args.sharp_read_keys
        self.layer_memory = self.slot_memory = self.memory = None
        self.left_out = None  # the part of a hybrid memory the second session goes without (without())
        self.gated = args.gated
        self.slots_in_layer = args.slot_reading == "memory_layer"
        vector_layers = tuple(int(index) for index in args.vector_layers.split(",") if index)
        if vector_layers and (not self.slots_in_layer or args.memory_layer in vector_layers):
            raise ValueError(
                f"vector_layers {vector_layers} read the vectors beside the memory layer {args.memory_layer}: set "
                "slot_reading memory_layer and leave the memory layer out of them"
            )
        if self.slots_in_layer and args.memory_mode != "hybrid":
            raise ValueError(
                f"slot_reading memory_layer reads the vectors in the memory layer, which memory_mode {args.memory_mode} "
                "does not have both of: set memory_mode hybrid or slot_reading input"
            )
        if args.gated and args.memory_mode in ("context", "slots"):
            raise ValueError(
                f"memory_mode {args.memory_mode} has no memory layer to gate the adapters: set gated to false"
            )
        for name in (
            "open_adapters_before_memory",
            "hard_adapter_gate",
            "gate_held_open",
            "gate_open_on_notes",
            "train_only_gate",
        ):
            if getattr(args, name) and not args.gated:
                raise ValueError(f"{name} sets the gate's adapters, and gated is false: set it true")
        if args.gate_held_open and (args.gate_loss or args.gate_open_loss):
            raise ValueError(
                f"gate_held_open leaves the gate untrained, and gate_loss {args.gate_loss} and gate_open_loss "
                f"{args.gate_open_loss} train it: set both to 0"
            )
        if args.train_only_gate and (args.gate_held_open or not args.init_adapters or not args.init_memory):
            raise ValueError(
                "train_only_gate trains the gate of a finished run's adapters and memory: set init_adapters and "
                "init_memory to that run's output, and gate_held_open false"
            )
        if args.gate_samples and not (args.train_only_gate and args.hard_adapter_gate):
            raise ValueError(
                f"gate_samples {args.gate_samples} trains the gate on draws of a hard gate over frozen adapters: set "
                "train_only_gate and hard_adapter_gate true"
            )
        if args.gate_samples == 1:
            raise ValueError(
                "gate_samples compares each draw with the other copies of its question: set it to 2 or more"
            )
        self.gate_samples, self.gate_open_cost = args.gate_samples, args.gate_open_cost
        self.gate_text_cost = args.gate_text_cost if args.gate_samples else -1.0
        if args.echo and args.memory_mode not in ("memory", "hybrid"):
            raise ValueError(
                f"echo sets how notes are written into the memory layer, and memory_mode {args.memory_mode} writes "
                "none: set echo false"
            )
        device = next(text.parameters()).device
        if args.memory_mode in ("slots", "hybrid"):
            self.memory = self.slot_memory = SlotMemory(args.memory_slots, text.config.hidden_size).to(device)
            text.slot_memory = self.slot_memory
        if args.memory_mode not in ("context", "slots"):
            memory = DeltaMemory(
                text.config.hidden_size,
                args.memory_heads,
                args.key_dim,
                args.value_dim,
                args.key_shift,
                args.context_window,
                args.tie_query_key,
                args.gated,
                self.slots_in_layer,
                vector_layers,
            ).to(device)
            if args.gate_held_open:
                memory.hold_gate_open()
            self.layer_memory = install_memory(
                base,
                args.memory_layer,
                memory,
                args.open_adapters_before_memory,
                args.hard_adapter_gate,
                args.echo,
                args.write_chunk_words,
                args.memory_bf16,
                args.gate_open_on_notes,
            )
            self.layer_memory.sharp_read = args.sharp_read
            self.layer_memory.sharp_read_floor = args.sharp_read_floor
            self.memory = memory
        if args.memory_mode == "hybrid":
            self.memory = nn.ModuleDict({"matrix": memory, "slots": self.slot_memory})
        self.text, self.layers, self.layer = text, text.layers, args.memory_layer

    @contextmanager
    def bare_layers(self) -> Iterator[None]:
        """The decoder layers back in the places of the memory layer and of any VectorLayer, and no slot memory on the
        text model, so that a model or adapter saved meanwhile names its weights as the model without a memory does."""
        if self.slot_memory is not None:
            del self.text.slot_memory
        stand_ins = {index: layer for index, layer in enumerate(self.layers) if isinstance(layer, _LayerStandIn)}
        for index, layer in stand_ins.items():
            self.layers[index] = layer.layer
        try:
            yield
        finally:
            for index, layer in stand_ins.items():
                self.layers[index] = layer
            if self.slot_memory is not None:
                self.text.slot_memory = self.slot_memory

    @contextmanager
    def without(self, part: str | None) -> Iterator[None]:
        """Second sessions that go without one PARTS part of a hybrid memory: the matrix left empty or the vectors left
        out; the first session still writes both. None leaves the memory whole."""
        if part is not None and (self.mode != "hybrid" or part not in PARTS):
            raise ValueError(f"only a hybrid memory leaves out one of its parts {PARTS}, not {part!r} in {self.mode}")
        self.left_out = part
        try:
            yield
        finally:
            self.left_out = None

    def load(self, path: Path, config: dict) -> None:
        """The memory's weights from a run's memory.pt, whose memory settings must be `config`'s (MEMORY_SHAPE)."""
        if self.memory is None:
            raise ValueError(f"memory_mode {self.mode} has no memory to start from {path}: leave init_memory empty")
        saved = torch.load(path, map_location=next(self.memory.parameters()).device)
        # A setting a run saved before it existed holds its default.
        held = {name: saved["config"].get(name, MemoryArguments.__dataclass_fields__[name].default)
                for name in MEMORY_SHAPE}  # fmt: skip
        differ = {name: (held[name], config[name]) for name in MEMORY_SHAPE if held[name] != config[name]}
        if differ:
            raise ValueError(f"{path} holds a memory of other settings, (saved, this run's): {differ}")
        self.memory.load_state_dict(saved["memory"])

    def save(self, out: Path, config: dict) -> None:
        """The memory layer's weights and the run's memory settings to memory.pt."""
        if self.memory is not None:
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"memory": self.memory.state_dict(), "config": config}, out / "memory.pt")

    def _decode(self, recalled: torch.Tensor) -> torch.Tensor:
        return self.softcap(self.head(self.norm(recalled.to(torch.bfloat16))).float())

    def _second_session(
        self, ids: torch.Tensor, labels: torch.Tensor, slots: torch.Tensor | None, content: torch.Tensor
    ) -> tuple[dict, torch.Tensor]:
        """The model's inputs for second sessions ids [rows, tokens] and their labels: with the rows' memory vectors
        `slots` [rows, count, hidden], those vectors go in before each row's first user message content (`content`),
        as input embeddings, unlabelled."""
        if slots is None:
            return {"input_ids": ids}, labels
        inputs = insert_vectors(self.embed(ids), content, slots)
        return {"inputs_embeds": inputs}, insert_fill(labels, content, slots.shape[1], -100)

    @torch.no_grad()
    def _teacher(self, batch: Batch, taught: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """The base model's log-probabilities [answer tokens, vocab], adapters off and the memory empty, reading each
        `taught` question [questions] bool with its episode's notes before it (batch.teacher_questions), at every
        answer token in row order, and those tokens. One forward per episode, whose rows share where their answers
        stand."""
        if batch.teacher_questions is None:
            raise ValueError("answer_target teacher needs batches from build_batch with teacher")
        questions, labels = batch.teacher_questions.to(device), batch.teacher_labels.to(device)
        episode_of = batch.episode_of.to(device)
        if self.layer_memory is not None:
            self.layer_memory.begin(None)
        log_probs, tokens = [], []
        with base_model(self.model):
            for episode in episode_of[taught].unique_consecutive():
                rows = ((episode_of == episode) & taught).nonzero().squeeze(-1)
                wanted = labels[rows]
                length = int((wanted != -100).nonzero()[:, 1].max()) + 1
                wanted = wanted[:, :length]
                kept = (wanted[:, 1:] != -100).any(0).nonzero().squeeze(-1)
                logits = self.model(input_ids=questions[rows, :length], logits_to_keep=kept).logits
                targets = wanted[:, kept + 1]
                log_probs.append(logits[targets != -100].float().log_softmax(-1))
                tokens.append(targets[targets != -100])
        return torch.cat(log_probs), torch.cat(tokens)

    def _written_bank(
        self, pieces: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], batch: Batch, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The keys [episodes, tokens, heads, key_dim] and log write strengths [episodes, tokens] the first sessions'
        pieces wrote (join_banks), under sharp_read_keys `facts` only those at the stored values' keys."""
        episodes = len(batch.chunks[0].episodes)
        if self.sharp_read_keys == "written":
            return join_banks(pieces, episodes)
        if len(pieces) > 1:
            raise ValueError("sharp_read_keys facts reads notes written in one piece: set eval_chunk_words 0")
        rows, keys, log_weights = pieces[0]
        chunk = batch.chunks[0]
        at = (chunk.key_rows.to(device), chunk.key_positions.to(device))
        facts = torch.full_like(log_weights, float("-inf"))
        facts[at] = log_weights[at]
        return join_banks([(rows, keys, facts)], episodes)

    def _first_sessions(
        self, batch: Batch, device: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, tuple | None, tuple | None]:
        """Writes the batch's first sessions chunk after chunk, each piece into the state and the vectors its episode's
        pieces before it left. Returns the state each episode's notes leave [episodes, heads, value_dim, key_dim] and
        the keys of their stored values in chunk order (both None without a delta memory that writes), the vectors
        [episodes, slots, hidden] (None without a slot memory), for the write check the reads right after each
        checked token's write, the queries they read with and each one's episode (None when no piece states a
        value), and under sharp_read the keys and log write strengths the notes wrote (_written_bank; else None)."""
        writes_matrix = self.mode in ("memory", "hybrid")
        count = 0 if self.slot_memory is None else self.slot_memory.slots.shape[0]
        pieces = torch.zeros(len(batch.chunks[0].episodes), dtype=torch.long)
        for chunk in batch.chunks:
            pieces[chunk.episodes] += 1
        state = slots = None
        keys, now, queries, recall_episodes = [], [], [], []
        keep_bank = writes_matrix and self.layer_memory.sharp_read > 0
        banks = []
        for index, chunk in enumerate(batch.chunks):
            rows = chunk.episodes.to(device)
            graded = not self.write_grad_chunks or int(pieces[chunk.episodes].min()) - index <= self.write_grad_chunks
            notes, checked = chunk.notes.to(device), len(chunk.recall_rows) > 0
            with nullcontext() if graded else torch.no_grad():
                if writes_matrix:
                    recall = (chunk.recall_rows.to(device), chunk.recall_positions.to(device)) if checked else None
                    self.layer_memory.begin(
                        None if state is None else state[rows],
                        writes=slot_writes(chunk.writes.to(device), count, slots is not None),
                        recall_at=recall,
                        key_at=(chunk.key_rows.to(device), chunk.key_positions.to(device)),
                        keep_bank=keep_bank,
                    )
                if count:
                    written = write_slots(
                        self.model, notes, chunk.lengths.to(device), None if slots is None else slots[rows]
                    )
                elif writes_matrix:
                    self.model(input_ids=notes, logits_to_keep=1)
            # Outside the no_grad of a piece that gets none, so the rows it leaves keep their gradient.
            if count:
                slots = written if slots is None else slots.index_copy(0, rows, written)
            if writes_matrix:
                layer = self.layer_memory
                state = layer.written if state is None else state.index_copy(0, rows, layer.written)
                keys.append(layer.stored_keys)
                if keep_bank:
                    banks.append((rows, *layer.bank_written))
                if checked:
                    now.append(layer.recalled_now)
                    queries.append(layer.recall_queries)
                    recall_episodes.append(rows[chunk.recall_rows.to(device)])
        recalled = (torch.cat(now), torch.cat(queries), torch.cat(recall_episodes)) if now else None
        bank = self._written_bank(banks, batch, device) if banks else None
        return state, torch.cat(keys) if keys else None, slots, recalled, bank

    def losses(
        self, batch: Batch, device: torch.device
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """The answer loss (cross-entropy on the answers' tokens, or with answer_target teacher the KL divergence from
        the base model that reads the notes in context); the checks' losses (`write`, `read`, `match`; zero without a delta memory), the loss on the
        replies of the asked ordinary conversations (`chat`; zero without them) and, for a gated memory, the losses
        that want its gate closed on those conversations (`gate`) and open where it answers from memory
        (`gate_open`); with sampled replies (memory.rollouts) the clipped policy loss on them (`policy`), which the
        answer loss leaves out; the logits [questions, kept, vocab] with their targets
        [questions, kept] (-100 where a row has no label) at the positions whose next token is labelled in some row;
        and per check whether the memory decodes each checked token (`write_now`, `write_end`, and `read`, the answer
        tokens the memory's read decodes at the question), whether each question's query is nearest its fact's key
        (`match`) and whether each reply token of a conversation is the greedy choice (`chat_tokens`); for a gated
        memory also its gate at the positions that predict an answer token (`gate_answer`) and on the conversations'
        tokens (`gate_chat`), one value per memory call; with a teacher whether the top token is the teacher's at each
        answer token (`teacher_top`); with sampled replies whether each of their tokens is past the clip
        (`policy_clipped`)."""
        zero = torch.zeros((), device=device)
        names = ("write", "read", "match", "chat", "gate", "gate_open", "policy", "gate_policy", "gate_text_policy")
        checks = dict.fromkeys(names, zero)
        state, hits = None, {}
        policy = batch.policy.to(device)
        # A gate policy asks each question `samples` times, every copy plainly labelled (no teacher, no rollouts).
        samples = self.gate_samples if torch.is_grad_enabled() else 0
        questions, labels = batch.questions.to(device), batch.labels.to(device)
        row_episodes, content = batch.episode_of.to(device), batch.question_content.to(device)
        if samples:
            if policy.any():
                raise ValueError("gate_samples trains the gate on labelled answers: leave rollout episodes out")
            questions, labels, row_episodes, content, policy = (
                rows.repeat_interleave(samples, 0) for rows in (questions, labels, row_episodes, content, policy)
            )
            taught, teacher = torch.zeros_like(policy), None
        else:
            taught = taught_rows(batch.kinds, self.answer_target).to(device) & ~policy
            teacher = self._teacher(batch, taught, device) if taught.any() else None
        episodes, stored_keys, slots, recalled, bank = self._first_sessions(batch, device)
        if episodes is not None:
            state = episodes[row_episodes]
            # A first session that states no value (a self-study text) has nothing for the write check to read.
            if recalled is not None:
                recalled_now, queries, recall_episodes = recalled
                now = self._decode(recalled_now)
                end = self._decode(self.layer_memory.memory.look_up(queries, episodes[recall_episodes]))
                now_targets, end_targets = batch.recall_targets.to(device), batch.recall_latest.to(device)
                write = {
                    "immediate": F.cross_entropy(now, now_targets),
                    "final": F.cross_entropy(end, end_targets, ignore_index=-100),
                }
                checks["write"] = (
                    write["immediate"] + write["final"] if self.write_check == "both" else write[self.write_check]
                )
                hits = {
                    "write_now": now.argmax(-1) == now_targets,
                    "write_end": (end.argmax(-1) == end_targets)[end_targets != -100],
                }
        if self.left_out == "matrix":
            state = episodes = None
        if self.left_out == "slots":
            slots = None
        # The vectors each question's row reads, in the memory layer or as its inputs.
        rows_vectors = None if slots is None else slots[row_episodes]
        vectors, layer_vectors = (None, rows_vectors) if self.slots_in_layer else (rows_vectors, None)
        if self.layer_memory is not None:
            read_at = query_at = None
            if state is not None and not samples:
                shift = 0 if vectors is None else vectors.shape[1]
                rows, positions = batch.read_rows.to(device), batch.read_positions.to(device)
                read_at = (rows, positions + shift * (positions >= content[rows]))
                rows, positions = batch.match_rows.to(device), batch.match_positions.to(device)
                query_at = (rows, positions + shift * (positions >= content[rows]))
            sharpen = None if state is None else self.layer_memory.sharpening(bank, row_episodes)
            self.layer_memory.begin(
                state, read_at=read_at, query_at=query_at, keep_gates=self.gated, vectors=layer_vectors, bank=sharpen
            )
        inputs, labels = self._second_session(questions, labels, vectors, content)
        kept = (labels[:, 1:] != -100).any(0).nonzero().squeeze(-1)
        if samples:
            self.layer_memory.adapter_gate.drawn = True
        try:
            logits = self.model(**inputs, logits_to_keep=kept).logits
        finally:
            if samples:
                self.layer_memory.adapter_gate.drawn = False
        if self.gated:
            gates = torch.stack(self.layer_memory.gates)[:, :, :-1]  # [calls, questions, tokens - 1]
            answering = gates[:, labels[:, 1:] != -100]
            checks["gate_open"] = -torch.log(answering.clamp(min=1e-6)).mean()
            hits["gate_answer"] = answering.detach().flatten()
        targets = labels[:, kept + 1]
        if samples:
            checks["gate_policy"], hits["gate_drawn_open"] = gate_policy_loss(
                logits, targets, labels, self.layer_memory.gates, self.layer_memory.draws, samples, self.gate_open_cost
            )
        loss, teacher_top = answer_loss(logits[~policy], targets[~policy], taught[~policy], teacher)
        if teacher_top is not None:
            hits["teacher_top"] = teacher_top
        if policy.any():
            old_log_probs = batch.old_log_probs.to(device)
            if vectors is not None:  # in step with the labels, which _second_session widened by the vectors
                old_log_probs = insert_fill(old_log_probs, content, vectors.shape[1], 0.0)
            old_log_probs = old_log_probs[policy][:, kept + 1]
            advantages = batch.advantages.to(device)[policy]
            checks["policy"], hits["policy_clipped"] = policy_loss(
                logits[policy], targets[policy], old_log_probs, advantages, self.policy_clip
            )
        if state is not None and not samples:
            read, read_targets = self._decode(self.layer_memory.recalled_read), batch.read_targets.to(device)
            checks["read"] = F.cross_entropy(read, read_targets)
            hits["read"] = read.argmax(-1) == read_targets
            if len(batch.match_targets):
                queries = self.layer_memory.queries
                # The mean over heads of the cosine of the question's query and each stored value's key.
                scores = torch.einsum("mhk,nhk->mn", queries, stored_keys) / (
                    queries.shape[1] * self.match_temperature
                )
                scores = scores.masked_fill(~batch.match_candidates.to(device), float("-inf"))
                match_targets = batch.match_targets.to(device)
                checks["match"] = F.cross_entropy(scores, match_targets)
                hits["match"] = scores.argmax(-1) == match_targets
        if len(batch.chat_rows):
            chat_rows, chats = batch.chat_rows.to(device), batch.chats.to(device)
            chat_labels, chat_content = batch.chat_labels.to(device), batch.chat_content.to(device)
            text_samples = samples if self.gate_text_cost >= 0 else 0
            if text_samples:
                chat_rows, chats, chat_labels, chat_content = (
                    rows.repeat_interleave(text_samples, 0) for rows in (chat_rows, chats, chat_labels, chat_content)
                )
            chat_vectors = None if slots is None else slots[chat_rows]
            if self.layer_memory is not None:
                chat_state = None if episodes is None else episodes[chat_rows]
                in_layer = chat_vectors if self.slots_in_layer else None
                sharpen = None if chat_state is None else self.layer_memory.sharpening(bank, chat_rows)
                self.layer_memory.begin(chat_state, keep_gates=self.gated, vectors=in_layer, bank=sharpen)
            chat_inputs, chat_labels = self._second_session(
                chats, chat_labels, None if self.slots_in_layer else chat_vectors, chat_content
            )
            chat_kept = (chat_labels[:, 1:] != -100).any(0).nonzero().squeeze(-1)
            if text_samples:
                self.layer_memory.adapter_gate.drawn = True
            try:
                chat_logits = self.model(**chat_inputs, logits_to_keep=chat_kept).logits
            finally:
                if text_samples:
                    self.layer_memory.adapter_gate.drawn = False
            if self.gated:
                # Every token up to a conversation's last reply token; the right padding after it is left out.
                spoken = (chat_labels != -100).int().flip(-1).cummax(-1).values.flip(-1).bool()
                gates = torch.stack(self.layer_memory.gates)[:, spoken]
                # -log(1 - gate): the cross-entropy of the gate against closed, written out as autocast allows it.
                checks["gate"] = -torch.log1p(-gates.clamp(max=1 - 1e-6)).mean()
                hits["gate_chat"] = gates.detach().flatten()
            chat_targets = chat_labels[:, chat_kept + 1]
            if text_samples:
                checks["gate_text_policy"], hits["gate_text_drawn_open"] = gate_policy_loss(
                    chat_logits, chat_targets, chat_labels, self.layer_memory.gates, self.layer_memory.draws,
                    text_samples, self.gate_text_cost,
                )  # fmt: skip
            checks["chat"] = F.cross_entropy(chat_logits.flatten(0, 1), chat_targets.flatten(), ignore_index=-100)
            hits["chat_tokens"] = (chat_logits.argmax(-1) == chat_targets)[chat_targets != -100]
        return loss, checks, logits, targets, hits


def _tally(model: MemoryModel, tokenizer, args: MemoryArguments, records: list[dict], batch_size: int, device) -> dict:
    """Per kind the questions answered whole, the questions, the answer tokens right and the answer tokens; per check
    the sum of its hits and their count. Tallies of disjoint records add up (_added)."""
    tally = {"hits": {}, "counts": {}, "tokens_right": {}, "tokens": {}, "check_sums": {}, "check_counts": {}}
    chunk_words = args.write_chunk_words if args.eval_chunk_words < 0 else args.eval_chunk_words
    for start in range(0, len(records), batch_size):
        batch = build_batch(tokenizer, records[start : start + batch_size], args.memory_mode, args.answer_form,
                            args.answer_target != "labels", args.echo, chunk_words)  # fmt: skip
        _, _, logits, targets, check_hits = model.losses(batch, device)
        labelled = targets != -100
        correct = logits.argmax(-1) == targets
        rows = zip(batch.kinds, (correct | ~labelled).all(-1).tolist(), (correct & labelled).sum(-1).tolist(),
                   labelled.sum(-1).tolist(), strict=True)  # fmt: skip
        for kind, whole, right, labels in rows:
            for name, count in (("hits", int(whole)), ("counts", 1), ("tokens_right", right), ("tokens", labels)):
                tally[name][kind] = tally[name].get(kind, 0) + count
        for name, hit in check_hits.items():
            tally["check_sums"][name] = tally["check_sums"].get(name, 0.0) + hit.float().sum().item()
            tally["check_counts"][name] = tally["check_counts"].get(name, 0) + hit.numel()
    return tally


def _added(tallies: list[dict]) -> dict:
    total = {name: {} for name in tallies[0]}
    for tally in tallies:
        for name, counts in tally.items():
            for key, count in counts.items():
                total[name][key] = total[name].get(key, 0) + count
    return total


def _scores(tally: dict) -> dict:
    hits, counts, tokens = tally["hits"], tally["counts"], tally["tokens"]
    result = {kind: round(hits[kind] / counts[kind], 4) for kind in counts}
    result["all"] = round(sum(hits.values()) / sum(counts.values()), 4)
    result |= {f"{kind}_tokens": round(tally["tokens_right"][kind] / tokens[kind], 4) for kind in tokens}
    sums, check_counts = tally["check_sums"], tally["check_counts"]
    result |= {name: round(sums[name] / check_counts[name], 4) for name in check_counts}
    return result


@torch.no_grad()
def evaluate(
    model: MemoryModel,
    tokenizer,
    args: MemoryArguments,
    batch_size: int,
    device: torch.device,
    replicas: ReplicaGroup | None = None,
) -> dict:
    """Share of questions whose every answer token (and the end token) is the greedy choice, per kind, on the same
    eval-split episodes every call (each eval_records file's first eval_episodes, or memory.people's); teacher forcing
    then gives exactly greedy decoding's verdict, and per kind the share of its answer tokens that are, as
    `<kind>_tokens`. With a memory, also the share of value tokens each write check decodes and of answer tokens the
    memory's read decodes; with a teacher, the share of answer tokens whose top token is the teacher's. With several
    eval_records files each file's scores are named `<file stem>/<score>`; a hybrid memory is also scored without each
    of its parts, as `no_<part>/<score>` (MemoryModel.without). COLLECTIVE with `replicas`: each scores its share of
    the episodes and every replica returns the scores of all."""
    paths = [path for path in args.eval_records.split(",") if path]
    if paths:
        sets = {Path(path).stem: [json.loads(line) for line in Path(path).read_text().splitlines()[: args.eval_episodes]]
                for path in paths}  # fmt: skip
    else:
        rng = random.Random(EVAL_SEED)
        sets = {"": [build_episode(rng, args.facts, "eval").record() for _ in range(args.eval_episodes)]}
    if len(sets) != max(1, len(paths)):
        raise ValueError(f"eval_records names two files with one stem: {args.eval_records}")
    result = {}
    model.model.eval()
    for name, records in sets.items():
        for part in (None, *PARTS) if model.mode == "hybrid" else (None,):
            share = records if replicas is None else records[replicas.rank :: replicas.size]
            with model.without(part):
                tally = _tally(model, tokenizer, args, share, batch_size, device)
            scores = _scores(tally if replicas is None else _added(replicas.gather(tally)))
            prefix = (f"{name}/" if len(sets) > 1 else "") + ("" if part is None else f"no_{part}/")
            result |= {prefix + key: value for key, value in scores.items()}
    model.model.train()
    return result
