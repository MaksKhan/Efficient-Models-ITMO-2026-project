"""Validated public entry point; CPU reference does not require Triton."""

import torch

from .format import PackedInt4, validate_input


@torch.no_grad()
def quantize(weight: torch.Tensor, group_size: int = 128) -> PackedInt4:
    """Quantize a finite FP16 CUDA matrix, including non-contiguous inputs."""
    n, k = validate_input(weight, group_size)
    if weight.device.type != "cuda":
        raise ValueError("Triton quantize requires a CUDA tensor; use quantize_reference on CPU")
    from .kernels import quantize_pack_kernel

    groups = (k + group_size - 1) // group_size
    packed = torch.empty((n, (k + 1) // 2), dtype=torch.int8, device=weight.device)
    scales = torch.empty((n, groups), dtype=torch.float16, device=weight.device)
    groups_per_program = 8
    grid = (n * ((groups + groups_per_program - 1) // groups_per_program),)
    with torch.cuda.device(weight.device):
        quantize_pack_kernel[grid](
            weight,
            packed,
            scales,
            k,
            weight.stride(0),
            weight.stride(1),
            group_size,
            groups_per_program,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return PackedInt4(packed, scales, (n, k), group_size)
