"""The adapter gate: a LoRA delta before the memory layer's first call is off (whole with open_before) and one after
it is scaled by each token's gate (with hard, 1 above a threshold and 0 below), a checkpoint recompute reads the gate
its first pass read, expert LoRA rows follow their tokens' gates through the grouped sort, a gated memory scales its
read by the gate, the gate can rise with how much the memory holds under a token's query, and a held-open gate is 1 on
every token with its weights frozen, and a gate open on notes is 1 while the first session writes."""

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, inject_adapter_in_model
from torch import nn

from halo.models.gradient_checkpointing import RecomputeScope
from memory.adapter_gate import AdapterGate
from memory.delta import GATE_OPEN_BIAS, DeltaMemory
from memory.mini import MemoryLayer, base_model

WIDTH, TOKENS = 8, 5


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(x))


def _lora_model() -> nn.Module:
    torch.manual_seed(0)
    model = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=["first", "second"]), _Tiny())
    for module in (model.first, model.second):
        nn.init.normal_(module.lora_B["default"].weight)
    return model


def _delta(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The layer's whole LoRA delta, by its weights: calling lora_B would run the gate's hook."""
    down, up = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    return F.linear(F.linear(x, down), up) * layer.scaling["default"]


class _Experts(nn.Module):
    """The grouped compute's protocol at one rank: rows sorted by expert, the adapters' input through the dropout slot,
    the rows put back in token order."""

    ep_size, _use_grouped_mm = 1, True

    def __init__(self):
        super().__init__()
        self.expert_lora_dropout = nn.Identity()

    def _sort_tokens_for_grouped_mm(self, tokens, experts, weights, *, recv_counts):
        order = torch.argsort(experts[:, 0], stable=True)
        return tokens[order], None, order, None, None, None

    def _compute_experts(self, tokens, experts, weights, output_dtype, *, recv_counts):
        rows, _, order, *_ = self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
        out = torch.empty_like(rows)
        out[order] = self.expert_lora_dropout(rows)
        return out


def test_a_delta_before_the_first_call_is_off_and_one_after_it_follows_each_tokens_gate():
    model = _lora_model()
    gate = AdapterGate(model, model)
    opened = torch.rand(1, TOKENS, generator=torch.Generator().manual_seed(1))
    model.first.register_forward_hook(lambda *_: gate.set(opened))
    x = torch.randn(1, TOKENS, WIDTH)
    hidden = model.first.base_layer(x)
    expected = model.second.base_layer(hidden) + opened[..., None] * _delta(model.second, hidden)
    torch.testing.assert_close(model(x), expected)


def test_open_before_leaves_a_delta_before_the_first_call_whole():
    model = _lora_model()
    gate, experts = AdapterGate(model, model, open_before=True), _Experts()
    gate.gate_experts(experts)
    x = torch.randn(1, TOKENS, WIDTH)
    hidden = model.first.base_layer(x) + _delta(model.first, x)
    torch.testing.assert_close(model(x), model.second.base_layer(hidden) + _delta(model.second, hidden))
    tokens = torch.randn(TOKENS, WIDTH)
    out = experts._compute_experts(
        tokens, torch.tensor([[1], [0], [1], [0], [1]]), None, tokens.dtype, recv_counts=None
    )
    torch.testing.assert_close(out, tokens)


def test_a_hard_gate_leaves_a_delta_whole_above_its_threshold_and_off_below():
    model = _lora_model()
    gate = AdapterGate(model, model, hard=True)
    opened = torch.tensor([[0.3, 0.7, 0.01, 0.99, 0.5]])
    model.first.register_forward_hook(lambda *_: gate.set(opened))
    x = torch.randn(1, TOKENS, WIDTH)
    hidden = model.first.base_layer(x)
    rounded = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]])
    expected = model.second.base_layer(hidden) + rounded[..., None] * _delta(model.second, hidden)
    torch.testing.assert_close(model(x), expected)
    gate.threshold = 0.9
    stricter = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0]])
    expected = model.second.base_layer(hidden) + stricter[..., None] * _delta(model.second, hidden)
    torch.testing.assert_close(model(x), expected)


def test_a_recompute_reads_the_gate_of_its_first_pass():
    model = _lora_model()
    gate = AdapterGate(model, model)
    x = torch.randn(1, TOKENS, WIDTH)
    scope = RecomputeScope()
    gate.set(torch.full((1, TOKENS), 0.25))
    with scope:
        first = model.second(x)
    gate.set(torch.full((1, TOKENS), 0.75))
    with scope:
        again = model.second(x)
    torch.testing.assert_close(again, first)
    torch.testing.assert_close(first, model.second.base_layer(x) + 0.25 * _delta(model.second, x))


def test_expert_rows_follow_their_tokens_gates_and_the_slot_clears_after_the_compute():
    model = _lora_model()
    gate, experts = AdapterGate(model, model), _Experts()
    gate.gate_experts(experts)
    tokens = torch.randn(TOKENS, WIDTH)
    routes = torch.tensor([[3], [0], [2], [0], [1]])
    opened = torch.rand(1, TOKENS, generator=torch.Generator().manual_seed(2))
    gate.set(opened)
    out = experts._compute_experts(tokens, routes, None, tokens.dtype, recv_counts=None)
    torch.testing.assert_close(out, tokens * opened[0, :, None])
    assert experts.expert_lora_dropout.scale is None
    gate.current = None
    out = experts._compute_experts(tokens, routes, None, tokens.dtype, recv_counts=None)
    torch.testing.assert_close(out, torch.zeros_like(tokens))


def test_a_gated_memory_scales_its_read_by_a_gate_that_starts_open():
    torch.manual_seed(3)
    memory = DeltaMemory(WIDTH * 4, 2, 4, 4, gated=True)
    ungated = DeltaMemory(WIDTH * 4, 2, 4, 4)
    ungated.load_state_dict(
        {name: value for name, value in memory.state_dict().items() if name.split(".")[0] not in ("gate", "found")}
    )
    nn.init.normal_(memory.out.weight)
    ungated.out.weight.data.copy_(memory.out.weight)
    hidden = torch.randn(1, TOKENS, WIDTH * 4)
    opened = torch.sigmoid(torch.tensor(GATE_OPEN_BIAS))
    torch.testing.assert_close(memory.gate_of(hidden, None), torch.full((1, TOKENS), opened.item()))
    gated_out = memory(hidden)[0]
    torch.testing.assert_close(gated_out - hidden, opened * (ungated(hidden)[0] - hidden))


def test_the_gate_rises_with_how_much_each_head_read_once_trained_to():
    memory = DeltaMemory(WIDTH * 4, 2, 4, 4, gated=True)
    nn.init.constant_(memory.found.weight, 1.0)
    reads = torch.zeros(1, 2, 2, 4)
    reads[0, 1] = 3.0
    gate = memory.gate_of(torch.randn(1, 2, WIDTH * 4), reads)
    torch.testing.assert_close(gate[0, 0], torch.sigmoid(torch.tensor(GATE_OPEN_BIAS)))
    torch.testing.assert_close(
        gate[0, 1], torch.sigmoid(torch.tensor(GATE_OPEN_BIAS) + 2 * torch.log1p(torch.tensor(6.0)))
    )


def test_a_held_open_gate_is_one_on_every_token_and_its_weights_stay_out_of_training():
    torch.manual_seed(4)
    memory = DeltaMemory(WIDTH * 4, 2, 4, 4, gated=True)
    nn.init.normal_(memory.gate.weight)
    nn.init.constant_(memory.found.weight, 1.0)
    ungated = DeltaMemory(WIDTH * 4, 2, 4, 4)
    ungated.load_state_dict(
        {name: value for name, value in memory.state_dict().items() if name.split(".")[0] not in ("gate", "found")}
    )
    nn.init.normal_(memory.out.weight)
    ungated.out.weight.data.copy_(memory.out.weight)
    hidden = torch.randn(1, TOKENS, WIDTH * 4)
    assert not torch.allclose(memory.gate_of(hidden, None), torch.ones(1, TOKENS))
    memory.hold_gate_open()
    torch.testing.assert_close(memory.gate_of(hidden, torch.full((1, TOKENS, 2, 4), 3.0)), torch.ones(1, TOKENS))
    torch.testing.assert_close(memory(hidden)[0], ungated(hidden)[0])
    held = [*memory.gate.parameters(), *memory.found.parameters()]
    assert not any(param.requires_grad for param in held)
    trained = [param for name, param in memory.named_parameters() if name.split(".")[0] not in ("gate", "found")]
    assert all(param.requires_grad for param in trained)


def test_holding_an_ungated_memorys_gate_open_raises():
    with pytest.raises(ValueError, match="build it gated"):
        DeltaMemory(WIDTH * 4, 2, 4, 4).hold_gate_open()


def test_a_gate_open_on_notes_is_one_while_writing_and_its_own_when_reading():
    torch.manual_seed(5)
    memory = DeltaMemory(WIDTH * 4, 2, 4, 4, gated=True)
    nn.init.normal_(memory.gate.weight)
    model = _lora_model()
    layer = MemoryLayer(nn.Identity(), memory, calls=1, adapter_gate=AdapterGate(model, model))
    hidden, writes = torch.randn(1, TOKENS, WIDTH * 4), torch.ones(1, TOKENS, dtype=torch.bool)
    layer.begin(None, writes=writes)
    layer(hidden)
    learned = layer.latest_gate
    assert not torch.allclose(learned, torch.ones(1, TOKENS))
    layer.notes_open = True
    layer.begin(None, writes=writes)
    layer(hidden)
    torch.testing.assert_close(layer.latest_gate, torch.ones(1, TOKENS))
    layer.begin(layer.written)
    layer(hidden)
    assert not torch.allclose(layer.latest_gate, torch.ones(1, TOKENS))


def test_the_base_model_leaves_frozen_adapters_frozen():
    model = get_peft_model(nn.Sequential(nn.Linear(4, 4)), LoraConfig(r=2, target_modules=["0"]))
    adapters = [param for name, param in model.named_parameters() if "lora_" in name]
    for param in adapters:
        param.requires_grad_(False)
    with base_model(model):
        pass
    assert adapters and not any(param.requires_grad for param in adapters)
