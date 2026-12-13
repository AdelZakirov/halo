"""A memory of vectors: each row's vectors go in before its position and its tokens keep their order around them, the
labels get unlabelled places there, the vectors take the gradient of what reads them, and the map from the slots'
hidden states starts as the identity. A memory layer that reads the vectors itself starts as it was, reads them in no
order, adds nothing where its gate is closed, and reads them with the matrix left empty; another layer that reads them
reads nothing before the memory layer's first call in a forward. With bf16 the memory layer reads in bf16 under autocast."""

import torch
from torch import nn

from memory.delta import DeltaMemory
from memory.mini import MemoryLayer, VectorLayer
from memory.slots import SlotMemory, VectorRead, insert_fill, insert_vectors


def test_each_rows_vectors_go_in_before_its_position_and_its_tokens_keep_their_order():
    embeds = torch.arange(8.0).view(2, 4, 1)
    vectors = torch.tensor([[[10.0], [11.0]], [[20.0], [21.0]]])
    out = insert_vectors(embeds, torch.tensor([1, 4]), vectors)
    assert out[..., 0].tolist() == [[0, 10, 11, 1, 2, 3], [4, 5, 6, 7, 20, 21]]


def test_the_labels_get_unlabelled_places_where_the_vectors_go():
    labels = torch.tensor([[1, 2, 3], [4, 5, 6]])
    assert insert_fill(labels, torch.tensor([0, 2]), 2, -100).tolist() == [
        [-100, -100, 1, 2, 3],
        [4, 5, -100, -100, 6],
    ]


def test_the_vectors_take_the_gradient_of_what_reads_them():
    vectors = torch.randn(1, 2, 3, requires_grad=True)
    out = insert_vectors(torch.zeros(1, 3, 3), torch.tensor([1]), vectors)
    weights = torch.randn_like(out)
    (out * weights).sum().backward()
    torch.testing.assert_close(vectors.grad, weights[:, 1:3])


def test_the_map_from_the_slots_hidden_states_starts_as_the_identity():
    memory = SlotMemory(4, 6)
    hidden = torch.randn(2, 4, 6)
    torch.testing.assert_close(memory.map(hidden), hidden)
    assert memory.slots.shape == (4, 6)


def _trained(module: nn.Module) -> nn.Module:
    torch.manual_seed(0)
    for param in module.parameters():
        nn.init.normal_(param, std=0.5)
    return module


def test_the_vector_read_starts_at_zero_and_reads_the_vectors_in_no_order():
    hidden, vectors = torch.randn(2, 5, 16), torch.randn(2, 4, 16)
    assert torch.equal(VectorRead(16, 2, 8)(hidden, vectors), torch.zeros(2, 5, 16))
    read = _trained(VectorRead(16, 2, 8))
    torch.testing.assert_close(read(hidden, vectors), read(hidden, vectors.flip(1)))
    assert not torch.allclose(read(hidden, vectors), read(hidden, torch.randn(2, 4, 16)))


def test_a_closed_gate_adds_nothing_of_the_vectors():
    memory = _trained(DeltaMemory(16, 2, 8, 8, read_vectors=True))
    hidden, reads, vectors = torch.randn(2, 5, 16), torch.randn(2, 5, 2, 8), torch.randn(2, 4, 16)
    torch.testing.assert_close(memory.add_read(hidden, reads, torch.zeros(2, 5), vectors), hidden)
    opened = memory.add_read(hidden, reads, torch.ones(2, 5), vectors)
    torch.testing.assert_close(
        opened - memory.add_read(hidden, reads, torch.ones(2, 5)), memory.vector_read(hidden, vectors)
    )


def test_the_memory_layer_reads_the_vectors_it_was_given_with_the_matrix_empty():
    memory = _trained(DeltaMemory(16, 2, 8, 8, read_vectors=True))
    layer = MemoryLayer(nn.Identity(), memory, calls=1)
    hidden, vectors = torch.randn(2, 5, 16), torch.randn(2, 4, 16)
    layer.begin(None)
    assert torch.equal(layer(hidden), hidden)
    layer.begin(None, vectors=vectors)
    torch.testing.assert_close(layer(hidden), hidden + memory.vector_read(hidden, vectors))


def test_a_vector_layer_reads_only_after_the_memory_layers_first_call_in_the_forward():
    memory = _trained(DeltaMemory(16, 2, 8, 8, read_vectors=True, vector_layers=(3,)))
    layer = MemoryLayer(nn.Identity(), memory, calls=1)
    reader = VectorLayer(nn.Identity(), memory.layer_reads["3"], layer.vector_input)
    hidden, vectors = torch.randn(2, 5, 16), torch.randn(2, 4, 16)
    layer.begin(None, vectors=vectors)
    assert torch.equal(reader(hidden), hidden)
    layer(hidden)
    torch.testing.assert_close(reader(hidden), hidden + memory.layer_reads["3"](hidden, vectors))
    layer.start_forward()
    assert torch.equal(reader(hidden), hidden)


def test_a_bf16_memory_layer_reads_as_its_memory_does_under_bf16_autocast():
    memory = _trained(DeltaMemory(16, 2, 8, 8, read_vectors=True))
    layer = MemoryLayer(nn.Identity(), memory, calls=1)
    hidden, vectors, state = torch.randn(2, 5, 16), torch.randn(2, 4, 16), torch.randn(2, 2, 8, 8)
    layer.begin(state, vectors=vectors)
    full = layer(hidden)
    layer.bf16 = True
    layer.begin(state, vectors=vectors)
    half = layer(hidden)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = memory.add_read(hidden, memory.read_heads(hidden, state), None, vectors)
    assert half.dtype == torch.float32
    torch.testing.assert_close(half, expected.float())
    assert not torch.equal(half, full)
    torch.testing.assert_close(half, full, atol=0.1, rtol=0.05)
