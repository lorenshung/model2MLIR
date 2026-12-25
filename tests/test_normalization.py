"""Normalization and variance against eager PyTorch, with every result that ATen returns."""

import pytest
import torch
import torch.nn.functional as F
from tests.test_structural_ops import FlatResults, assert_native

import m2m

A = torch.ops.aten
F16, BF16, F32, F64 = torch.float16, torch.bfloat16, torch.float32, torch.float64
FLOATS = pytest.mark.parametrize("dtype", [F16, BF16, F32, F64], ids=str)
AFFINE = pytest.mark.parametrize("affine", ["", "weight", "bias", "weight and bias"])
VALUES = torch.randn((4, 5, 6), generator=torch.Generator().manual_seed(0)) * 3 + 1


class Results(FlatResults):
    def forward(self, x):
        return self.fn(x)


def check(tmp_path, call, x, dtype):
    """Compare every result in f64. A half type may differ by one unit in the last place."""
    assert_native(tmp_path, lambda x: tuple(result.double() for result in call(x.to(dtype))), x,
                  rtol=max(torch.finfo(dtype).eps, 1e-5), atol=0 if dtype in (F16, BF16) else 1e-5)


def parameters(x, affine):
    return x[0, 0] if "weight" in affine else None, x[1, 1] if "bias" in affine else None


@FLOATS
@AFFINE
def test_layer_norm_returns_its_statistics(tmp_path, dtype, affine):
    check(tmp_path, lambda x: A.native_layer_norm.default(x, [6], *parameters(x, affine), 1e-5), VALUES, dtype)


def test_layer_norm_with_only_a_bias_does_not_scale(tmp_path):
    check(tmp_path, lambda x: (F.layer_norm(x, (6,), None, x[1, 1]),), VALUES, F32)


def test_layer_norm_statistics_over_two_axes_with_an_infinite_element(tmp_path):
    x = VALUES.clone()
    x[1, 2, 3] = torch.inf
    check(tmp_path, lambda x: A.native_layer_norm.default(x, [5, 6], None, None, 1e-5), x, F32)


@pytest.mark.parametrize("call", [
    lambda x: A.native_layer_norm.default(x.to(BF16), [6], x[0, 0], None, 1e-5),
], ids=["layer_norm"])
def test_the_statistics_of_a_half_input_take_the_type_of_an_f32_parameter(call):
    assert [result.dtype for result in call(VALUES)] == [BF16, F32, F32]
    outputs = m2m.convert(Results(call), (VALUES,)).module.ops.first.function_type.outputs
    assert [str(output.element_type) for output in outputs] == ["bf16", "f32", "f32"]


def test_arithmetic_on_such_statistics_is_refused():
    def call(x):
        output, mean, rstd = A.native_layer_norm.default(x.to(BF16), [6], x[0, 0], None, 1e-5)
        return mean + rstd

    assert call(VALUES).dtype is F32
    assert "aten_native_layer_norm" in m2m.convert(Results(call), (VALUES,)).opaque_calls
