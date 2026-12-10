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


@pytest.mark.parametrize(
    "shape,group_size",
    [((3, 128), 128), ((3, 129), 128), ((2, 1153), 1024), ((4, 9), 2)],
)
def test_gpu_exact_reference(shape, group_size):
    torch.manual_seed(42)
    w = torch.randn(shape, device="cuda", dtype=torch.float16)
    actual, expected = quantize(w, group_size), quantize_reference(w, group_size)
    torch.testing.assert_close(actual.scales, expected.scales, atol=0, rtol=0)
    assert torch.equal(actual.packed, expected.packed)


def test_gpu_strided_and_special_values():
    values = [7, -7, .5, -.5, 1.5, -1.5, 2.5, -2.5, 2**-24, -(2**-24), 0]
    w = torch.tensor([values] * 3, dtype=torch.float16, device="cuda").T
    actual, expected = quantize(w), quantize_reference(w)
    assert torch.equal(actual.scales, expected.scales)
    assert torch.equal(actual.packed, expected.packed)
