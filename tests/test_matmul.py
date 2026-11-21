"""Contract and an analytically known reference result, runnable on CPU."""

import pytest
import torch

from llm_int4 import matmul, matmul_reference, quantize_reference


def test_reference_known_result():
    w = torch.tensor([[7, -7, 0, 0], [0, 0, 7, -7]], dtype=torch.float16)
    q = quantize_reference(w, group_size=4)
    x = torch.tensor([[1, 2, 3, 4], [2, 0, 1, 0]], dtype=torch.bfloat16)
    actual = matmul_reference(x, q)
    expected = torch.tensor([[-7, -7], [14, 7]], dtype=torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("shape,dtype,error", [
    ((4,), torch.bfloat16, ValueError),
    ((1, 4), torch.float16, TypeError),
    ((1, 3), torch.bfloat16, ValueError),
    ((0, 4), torch.bfloat16, ValueError),
])
def test_invalid_activation(shape, dtype, error):
    q = quantize_reference(torch.ones((2, 4), dtype=torch.float16))
    with pytest.raises(error):
        matmul(torch.empty(shape, dtype=dtype), q)


def test_cpu_is_not_silently_used_by_kernel():
    q = quantize_reference(torch.ones((2, 4), dtype=torch.float16))
    with pytest.raises(ValueError, match="CUDA"):
        matmul(torch.ones((1, 4), dtype=torch.bfloat16), q)
