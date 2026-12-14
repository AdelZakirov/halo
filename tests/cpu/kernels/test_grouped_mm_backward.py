"""The ``halo/kernels/grouped_mm.py`` autograd wrapper, with a CPU reference for the CUDA-only ``F.grouped_mm``.
The reference enforces the kernel's matching-dtype and int32-offsets contracts, so a leak fails as on device."""

import pytest
import torch
import torch.nn.functional

from halo.kernels.grouped_mm import grouped_mm


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    """Mimics the kernel's contracts."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        # Offsets segment the shared dim (a's dim-1, b's dim-0) → stacked per-group [M, N].
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _inputs():
    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)  # int64 on purpose: forward must normalize to int32.
    return mat_a, mat_b, offs


def test_int64_offsets_are_normalized_and_grads_keep_input_dtype():
    mat_a, mat_b, offs = _inputs()
    out = grouped_mm(mat_a, mat_b, offs=offs)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert mat_a.grad is not None and mat_a.grad.dtype == torch.bfloat16
    assert mat_b.grad is not None and mat_b.grad.dtype == torch.bfloat16


@pytest.mark.parametrize("frozen", ["mat_a", "mat_b"])
def test_a_frozen_operand_saves_only_what_the_other_gradient_reads(frozen):
    """A frozen weight leaves the activation unsaved and a frozen activation the weight, with the trained operand's
    gradient unchanged against both trained."""
    mat_a, mat_b, offs = _inputs()
    grouped_mm(mat_a, mat_b, offs=offs).float().sum().backward()
    expected = {"mat_a": mat_a.grad, "mat_b": mat_b.grad}
    operands = {"mat_a": mat_a.detach().clone(), "mat_b": mat_b.detach().clone()}
    trained = "mat_b" if frozen == "mat_a" else "mat_a"
    operands[trained].requires_grad_()

    out = grouped_mm(operands["mat_a"], operands["mat_b"], offs=offs)
    saved_a, saved_b, _ = out.grad_fn.saved_tensors
    assert (saved_a is None) == (frozen == "mat_b") and (saved_b is None) == (frozen == "mat_a")
    out.float().sum().backward()
    assert torch.equal(operands[trained].grad, expected[trained])


def test_an_unread_output_runs_no_gemm_and_keeps_both_gradients(monkeypatch):
    """``compute_output=False`` runs no GEMM in the forward and returns the product's shape and dtype; its backward
    gives both operands the computed product's gradients."""
    mat_a, mat_b, offs = _inputs()
    grad = torch.randn(6, 4, dtype=torch.bfloat16)
    grouped_mm(mat_a, mat_b, offs=offs).backward(grad)
    expected = (mat_a.grad, mat_b.grad)
    mat_a.grad = mat_b.grad = None
    calls = []

    def counted(*args, **kwargs):
        calls.append(None)
        return _reference_grouped_mm(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", counted)
    out = grouped_mm(mat_a, mat_b, offs=offs, compute_output=False)
    assert not calls and (tuple(out.shape), out.dtype) == ((6, 4), torch.bfloat16)
    out.backward(grad)
    assert len(calls) == 2 and torch.equal(mat_a.grad, expected[0]) and torch.equal(mat_b.grad, expected[1])


@pytest.mark.parametrize("operands", ["two_dim_weight", "no_offsets"])
def test_an_unread_output_of_another_shape_is_refused(operands):
    mat_a, mat_b, offs = _inputs()
    mat_b, offs = (mat_b[0], offs) if operands == "two_dim_weight" else (mat_b, None)
    with pytest.raises(ValueError, match="compute_output=False"):
        grouped_mm(mat_a, mat_b, offs=offs, compute_output=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
