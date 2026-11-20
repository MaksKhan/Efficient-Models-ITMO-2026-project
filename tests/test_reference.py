"""Independent examples and invariants, runnable on a CPU laptop."""

import pytest
import torch

from llm_int4 import dequantize_reference, quantize, quantize_reference, unpack_int4


def test_known_bytes_and_signed_values():
    w = torch.tensor([list(range(-7, 8)) + [0]], dtype=torch.float16)
    result = quantize_reference(w)
    assert result.packed.dtype == torch.int8
    assert result.packed.tolist() == [[-87, -53, -19, 15, 33, 67, 101, 7]]
    assert result.scales.tolist() == [[1.0]]
    assert torch.equal(unpack_int4(result), w.to(torch.int8))
    assert torch.equal(dequantize_reference(result), w.float())


def test_rounding_is_ties_to_even():
    w = torch.tensor([[7, -7, .5, -.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5]], dtype=torch.float16)
    assert unpack_int4(quantize_reference(w)).tolist() == [[7, -7, 0, 0, 2, -2, 2, -2, 4, -4]]


def test_zero_groups_and_padding():
    result = quantize_reference(torch.zeros((3, 129), dtype=torch.float16))
    assert result.packed.shape == (3, 65)
    assert result.scales.shape == (3, 2)
    assert torch.count_nonzero(result.packed) == 0
    assert torch.all(result.scales == 1)


def test_fp16_subnormals_do_not_produce_zero_scales():
    w = torch.tensor([[0, 2**-24, -(2**-24), 2**-23, -(2**-23)]], dtype=torch.float16)
    result = quantize_reference(w)
    assert torch.all(result.scales > 0)
    assert torch.equal(dequantize_reference(result), w.float())


@pytest.mark.parametrize("shape", [(1, 1), (3, 127), (3, 128), (3, 129), (7, 257), (2, 1153)])
def test_reconstruction_bound_and_odd_tail(shape):
    torch.manual_seed(42)
    w = torch.randn(shape).half()
    result = quantize_reference(w)
    restored = dequantize_reference(result)
    scale = result.scales.float().repeat_interleave(128, 1)[:, :shape[1]]
    assert torch.all(torch.abs(restored - w.float()) <= 0.50001 * scale)
    assert torch.all((unpack_int4(result) >= -7) & (unpack_int4(result) <= 7))
    if shape[1] % 2:
        assert torch.all((result.packed[:, -1].to(torch.int16) & 240) == 0)


def test_each_group_has_its_own_scale():
    w = torch.cat((torch.ones(1, 128), torch.ones(1, 128) * 100), dim=1).half()
    result = quantize_reference(w)
    assert result.scales[0, 1] > result.scales[0, 0] * 90


@pytest.mark.parametrize("group_size", [2, 16, 64, 128, 256])
def test_group_size_and_non_contiguous_reference(group_size):
    w = torch.arange(3 * 33, dtype=torch.float16).reshape(33, 3).T
    assert not w.is_contiguous()
    result = quantize_reference(w, group_size)
    assert result.shape == tuple(w.shape)
    assert result.scales.shape[1] == (33 + group_size - 1) // group_size


def test_storage_accounting():
    result = quantize_reference(torch.zeros((4, 256), dtype=torch.float16))
    storage = result.storage_bytes()
    assert storage["original_fp16_bytes"] == 2048
    assert storage["packed_bytes"] == 512
    assert storage["scale_bytes"] == 16
    assert storage["packed_compression"] == 4
    assert storage["total_compression"] == pytest.approx(256 / 66)
    assert result.packed.untyped_storage().nbytes() == storage["packed_bytes"]
    assert result.scales.untyped_storage().nbytes() == storage["scale_bytes"]


@pytest.mark.parametrize("value", [torch.zeros(3), torch.zeros(1, 2, 3), torch.zeros(0, 2)])
def test_rejects_invalid_shapes(value):
    with pytest.raises(ValueError):
        quantize_reference(value.half())


def test_rejects_wrong_dtype_and_cpu_triton_call():
    with pytest.raises(TypeError):
        quantize_reference(torch.zeros((2, 2)))
    with pytest.raises(ValueError, match="CUDA"):
        quantize(torch.zeros((2, 2), dtype=torch.float16))


@pytest.mark.parametrize("group_size", [0, 1, 3, 129, 2048, True])
def test_rejects_invalid_group_size(group_size):
    with pytest.raises(ValueError):
        quantize_reference(torch.zeros((2, 2), dtype=torch.float16), group_size)
