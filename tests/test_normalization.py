"""Normalization and variance against eager PyTorch, with every result that ATen returns."""

import torch
import torch.nn.functional as F
from tests.test_structural_ops import assert_native

F16, BF16, F32 = torch.float16, torch.bfloat16, torch.float32
VALUES = torch.randn((4, 5, 6), generator=torch.Generator().manual_seed(0)) * 3 + 1


def check(tmp_path, call, x, dtype):
    """Compare every result in f64. A half type may differ by one unit in the last place."""
    assert_native(tmp_path, lambda x: tuple(result.double() for result in call(x.to(dtype))), x,
                  rtol=max(torch.finfo(dtype).eps, 1e-5), atol=0 if dtype in (F16, BF16) else 1e-5)


def test_layer_norm_with_only_a_bias_does_not_scale(tmp_path):
    check(tmp_path, lambda x: (F.layer_norm(x, (6,), None, x[1, 1]),), VALUES, F32)
