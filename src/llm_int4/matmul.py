"""Inference-only BF16 activations @ packed INT4 weights.T."""

from dataclasses import dataclass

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


@dataclass(frozen=True)
class MatmulConfig:
    """Explicit, serializable launch parameters; benchmark choices are auditable."""
    block_m: int = 32
    block_n: int = 64
    block_k: int = 64
    num_warps: int = 4
    num_stages: int = 2
    paired: bool = True

    def __post_init__(self):
        for value, minimum in [(self.block_m, 16), (self.block_n, 16), (self.block_k, 32)]:
            if value < minimum or value & (value - 1):
                raise ValueError('tile dimensions must be supported powers of two')
        if self.num_warps not in (4, 8) or self.num_stages not in (2, 3, 4):
            raise ValueError('unsupported launch configuration')


@torch.no_grad()
def matmul(x: torch.Tensor, weight: PackedInt4, *, config: MatmulConfig | None = None) -> torch.Tensor:
    """Return BF16 [M, N]; decode weights in tiles, accumulate in FP32.

    Uses BF16 Tensor Cores on NVIDIA sm80+; no full dequantized matrix.
    Positive input strides and partial M/N/K tiles are supported.
    """
    m, n, k = validate_matmul(x, weight)
    matmul_backend(x.device)
    from .matmul_kernel import int4_matmul_kernel, int4_matmul_paired_kernel

    output = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    config = config or MatmulConfig(block_m=16 if m <= 16 else 32)
    grid = ((m + config.block_m - 1) // config.block_m,
            (n + config.block_n - 1) // config.block_n)
    kernel = int4_matmul_paired_kernel if config.paired else int4_matmul_kernel
    with torch.cuda.device(x.device):
        kernel[grid](
            x, weight.packed, weight.scales, output,
            m, n, k, x.stride(0), x.stride(1), weight.group_size,
            config.block_m, config.block_n, config.block_k,
            num_warps=config.num_warps, num_stages=config.num_stages,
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
