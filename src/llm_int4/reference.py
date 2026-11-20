"""Readable PyTorch oracle; usable on CPU without importing Triton."""

import torch
import torch.nn.functional as F

from .format import MIN_FP16_SCALE, QMAX, QMIN, PackedInt4, validate_input


@torch.no_grad()
def quantize_reference(weight: torch.Tensor, group_size: int = 128) -> PackedInt4:
    """Quantize finite FP16 inputs using the *stored* FP16 scale.

    q = clamp(round_even(float32(w) / float32(scale_fp16)), -7, 7).
    A zero group uses scale=1. Positive scales cannot underflow to zero.
    """
    n, k = validate_input(weight, group_size)
    groups = (k + group_size - 1) // group_size
    padded = F.pad(weight.float(), (0, groups * group_size - k))
    blocks = padded.reshape(n, groups, group_size)
    amax = blocks.abs().amax(dim=-1)
    scale_fp32 = (amax / QMAX).clamp_min(MIN_FP16_SCALE)
    scale_fp32 = torch.where(amax == 0, torch.ones_like(scale_fp32), scale_fp32)
    scales = scale_fp32.to(torch.float16).contiguous()
    q = torch.round(blocks / scales.float().unsqueeze(-1))
    q = q.clamp(QMIN, QMAX).to(torch.int8).reshape(n, -1)[:, :k]
    if k % 2:
        q = F.pad(q, (0, 1))
    # The signed INT8 conversion preserves the byte's bit pattern.
    packed = ((q[:, 0::2].to(torch.int16) & 15) | ((q[:, 1::2].to(torch.int16) & 15) << 4))
    return PackedInt4(packed.to(torch.int8).contiguous(), scales, (n, k), group_size)


@torch.no_grad()
def unpack_int4(weight: PackedInt4) -> torch.Tensor:
    """Unpack signed values, without applying scales; return [N, K] INT8."""
    n, k = weight.shape
    bits = weight.packed.to(torch.int16) & 255
    low = ((bits & 15) ^ 8) - 8
    high = (((bits >> 4) & 15) ^ 8) - 8
    q = torch.stack((low, high), dim=-1).reshape(n, -1)
    return q[:, :k].to(torch.int8)


@torch.no_grad()
def dequantize_reference(weight: PackedInt4, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Full matrix reconstruction for checks only, not the future fast matmul."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("dequantization dtype must be floating point")
    q = unpack_int4(weight).float()
    scales = weight.scales.float().repeat_interleave(weight.group_size, dim=1)
    return (q * scales[:, : weight.shape[1]]).to(dtype)
