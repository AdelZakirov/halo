"""The attention residual kernel sums in fp64 on the GPUs that run fp64 at full rate and in fp32 on the others."""

import pytest
import torch

from halo.kernels import attention_residual


@pytest.mark.parametrize(
    ("capability", "dtype"),
    [
        ((8, 0), torch.float64),
        ((9, 0), torch.float64),
        ((10, 0), torch.float64),
        ((10, 3), torch.float32),
        ((12, 0), torch.float32),
    ],
)
def test_the_sums_run_in_fp64_only_where_the_gpu_runs_it_at_full_rate(monkeypatch, capability, dtype):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert attention_residual._sum_dtype(torch.device("cuda", 0)) == dtype


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
