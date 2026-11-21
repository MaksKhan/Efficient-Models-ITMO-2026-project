"""Inference-only BF16 activations @ packed INT4 weights.T."""

import torch

from .format import PackedInt4


def validate_matmul(x: torch.Tensor, weight: PackedInt4) -> tuple[int, int, int]:
    if not isinstance(weight, PackedInt4):
        raise TypeError("weight must be PackedInt4")
    if x.ndim != 2:
        raise ValueError("x must be a 2D matrix [tokens, in_features]")
    if x.dtype != torch.bfloat16:
        raise TypeError("x must have dtype torch.bfloat16")
    if x.shape[0] == 0:
        raise ValueError("x must contain at least one token")
    if x.shape[1] != weight.shape[1]:
        raise ValueError("x and weight must have the same in_features")
    if x.device != weight.packed.device:
        raise ValueError("x and weight must be on the same device")
    return x.shape[0], weight.shape[0], weight.shape[1]


def matmul_backend(device: torch.device) -> str:
    """Validate native BF16 Tensor Core support."""
    if device.type != "cuda":
        raise ValueError("Triton matmul requires CUDA; use matmul_reference on CPU")
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError("BF16 Tensor Cores require NVIDIA compute capability >= 8.0")
    return "tensorcore"


@torch.no_grad()
def matmul(x: torch.Tensor, weight: PackedInt4) -> torch.Tensor:
    """Return BF16 [M, N]; decode weights in tiles, accumulate in FP32.

    Uses BF16 Tensor Cores on NVIDIA sm80+; no full dequantized matrix.
    Positive input strides and partial M/N/K tiles are supported.
    """
    m, n, k = validate_matmul(x, weight)
    matmul_backend(x.device)
    from .matmul_kernel import int4_matmul_kernel

    output = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    block_m = 16 if m <= 16 else 32
    block_n = 64
    block_k = 64
    grid = ((m + block_m - 1) // block_m, (n + block_n - 1) // block_n)
    with torch.cuda.device(x.device):
        int4_matmul_kernel[grid](
            x, weight.packed, weight.scales, output,
            m, n, k, x.stride(0), x.stride(1), weight.group_size,
            block_m, block_n, block_k,
            num_warps=4, num_stages=2,
        )
    return output


@torch.no_grad()
def matmul_reference(x: torch.Tensor, weight: PackedInt4) -> torch.Tensor:
    """Full dequantization oracle only; FP32 matmul, BF16 operands and output.

    On CUDA, callers must disable TF32 for a full-precision FP32 oracle.
    The production kernel never calls this function.
    """
    validate_matmul(x, weight)
    from .reference import dequantize_reference

    w_bf16 = dequantize_reference(weight, dtype=torch.bfloat16)
    return (x.float() @ w_bf16.float().T).to(torch.bfloat16)
