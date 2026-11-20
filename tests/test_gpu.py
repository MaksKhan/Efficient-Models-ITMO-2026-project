"""GPU checks are explicitly skipped on CPU, never counted as GPU passes."""

import importlib.util

import pytest
import torch

from llm_int4 import quantize, quantize_reference

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
        reason="NVIDIA CUDA and Triton are required",
    ),
]


@pytest.mark.parametrize("shape", [(1, 1), (3, 127), (3, 128), (3, 129), (7, 257), (2, 1153)])
def test_gpu_exact_reference(shape):
    torch.manual_seed(42)
    w = torch.randn(shape, device="cuda", dtype=torch.float16)
    actual, expected = quantize(w), quantize_reference(w)
    torch.testing.assert_close(actual.scales, expected.scales, atol=0, rtol=0)
    assert torch.equal(actual.packed, expected.packed)


def test_gpu_strided_and_special_values():
    values = [7, -7, .5, -.5, 1.5, -1.5, 2.5, -2.5, 2**-24, -(2**-24), 0]
    w = torch.tensor([values] * 3, dtype=torch.float16, device="cuda").T
    actual, expected = quantize(w), quantize_reference(w)
    assert torch.equal(actual.scales, expected.scales)
    assert torch.equal(actual.packed, expected.packed)


@pytest.mark.parametrize("group_size", [2, 256, 1024])
def test_gpu_additional_group_sizes(group_size):
    torch.manual_seed(43)
    w = torch.randn((3, 1153), dtype=torch.float16, device="cuda")
    actual, expected = quantize(w, group_size), quantize_reference(w, group_size)
    assert torch.equal(actual.scales, expected.scales)
    assert torch.equal(actual.packed, expected.packed)
