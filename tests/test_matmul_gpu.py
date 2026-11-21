"""Numerical, tail, stride and workspace checks on the actual Triton matmul."""

import importlib.util

import pytest
import torch

from llm_int4 import matmul, matmul_reference, quantize, quantize_reference

HAS_CUDA = torch.cuda.is_available()
HAS_BF16 = HAS_CUDA and torch.cuda.get_device_capability()[0] >= 8
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(
    not HAS_BF16 or importlib.util.find_spec("triton") is None,
    reason="NVIDIA sm80+ and Triton are required for native BF16 matmul",
)]


@pytest.fixture(autouse=True)
def full_precision_oracle():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.parametrize("m,n,k,group_size", [
    (1, 1, 1, 128), (1, 17, 129, 128), (3, 7, 33, 128),
    (17, 65, 127, 128), (33, 63, 128, 128), (65, 67, 257, 128),
    (5, 13, 1153, 128), (4, 9, 67, 2), (4, 9, 513, 256),
    (4, 9, 1153, 1024),
])
def test_gpu_matmul(m, n, k, group_size):
    torch.manual_seed(123)
    x = torch.randn((m, k), device="cuda").bfloat16()
    w = (torch.randn((n, k), device="cuda") * .02).half()
    for q in (quantize_reference(w, group_size), quantize(w, group_size)):
        actual = matmul(x, q)
        expected = matmul_reference(x, q)
        assert actual.shape == (m, n) and actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, atol=.002, rtol=.01)


def test_strided_activations_and_zero_weights():
    x = torch.randn((67, 11), device="cuda").bfloat16().T[:, ::2]
    q = quantize(torch.zeros((35, x.shape[1]), device="cuda", dtype=torch.float16))
    assert torch.count_nonzero(matmul(x, q)) == 0
    q = quantize(torch.randn((35, x.shape[1]), device="cuda").half())
    torch.testing.assert_close(matmul(x, q), matmul_reference(x, q), atol=.01, rtol=.01)


def test_bf16_dynamic_range_is_not_replaced_by_fp16():
    # The BF16 activation 2**20 would overflow if converted to FP16.
    x = torch.tensor([[2**20, -(2**20)]], device="cuda", dtype=torch.bfloat16)
    q = quantize(torch.tensor([[7, 0], [0, -7]], device="cuda", dtype=torch.float16))
    actual = matmul(x, q)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, matmul_reference(x, q))


def test_workspace_is_only_the_output():
    x = torch.randn((1, 8192), device="cuda").bfloat16()
    q = quantize(torch.randn((2048, 8192), device="cuda").half())
    warmup = matmul(x, q)
    torch.cuda.synchronize()
    del warmup
    before = torch.cuda.memory_stats()['requested_bytes.all.current']
    torch.cuda.reset_peak_memory_stats()
    actual = matmul(x, q)
    torch.cuda.synchronize()
    extra = torch.cuda.memory_stats()['requested_bytes.all.peak'] - before
    assert extra <= actual.numel() * actual.element_size() + 4096


def test_known_exact_gpu_result():
    w = torch.tensor([[7, -7, 0, 0], [0, 0, 7, -7]], device="cuda", dtype=torch.float16)
    x = torch.tensor([[1, 2, 3, 4], [2, 0, 1, 0]], device="cuda", dtype=torch.bfloat16)
    expected = torch.tensor([[-7, -7], [14, 7]], device="cuda", dtype=torch.bfloat16)
    assert torch.equal(matmul(x, quantize(w, group_size=4)), expected)
