"""Storage contract shared by the quantizer and future INT4 matmul."""

from dataclasses import dataclass

import torch

MIN_FP16_SCALE = 2.0**-24
QMIN = -7
QMAX = 7


def validate_input(weight: torch.Tensor, group_size: int) -> tuple[int, int]:
    if weight.ndim != 2:
        raise ValueError("weight must be a 2D matrix [out_features, in_features]")
    if weight.dtype != torch.float16:
        raise TypeError("weight must have dtype torch.float16")
    if weight.shape[0] == 0 or weight.shape[1] == 0:
        raise ValueError("weight dimensions must be nonzero")
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, int)
        or group_size < 2
        or group_size > 1024
        or group_size & (group_size - 1)
    ):
        raise ValueError("group_size must be a power of two between 2 and 1024")
    return tuple(weight.shape)


@dataclass(frozen=True)
class PackedInt4:
    """Two's-complement INT4: even columns low nibble, odd columns high.

    Only q in [-7, 7] is produced. Code 0b1000 (-8) is unused. For an odd
    width, the final high nibble is zero. No full-precision weight is retained.
    """

    packed: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, int]
    group_size: int = 128

    def __post_init__(self) -> None:
        if len(self.shape) != 2 or min(self.shape) <= 0:
            raise ValueError("shape must contain two positive dimensions")
        if (
            not isinstance(self.group_size, int)
            or isinstance(self.group_size, bool)
            or self.group_size < 2
            or self.group_size > 1024
            or self.group_size & (self.group_size - 1)
        ):
            raise ValueError("invalid group_size")
        n, k = self.shape
        if self.packed.dtype != torch.int8:
            raise TypeError("packed must be torch.int8")
        if self.scales.dtype != torch.float16:
            raise TypeError("scales must be torch.float16")
        if tuple(self.packed.shape) != (n, (k + 1) // 2):
            raise ValueError("packed shape does not match original shape")
        if tuple(self.scales.shape) != (n, (k + self.group_size - 1) // self.group_size):
            raise ValueError("scale shape does not match original shape/group_size")
        if self.packed.device != self.scales.device:
            raise ValueError("packed and scales must be on the same device")
        if not self.packed.is_contiguous() or not self.scales.is_contiguous():
            raise ValueError("packed and scales must be contiguous")

    def storage_bytes(self) -> dict[str, int | float]:
        """Tensor payload only: exclude Python metadata, allocator and input W."""
        n, k = self.shape
        original = n * k * 2
        packed = self.packed.numel() * self.packed.element_size()
        scales = self.scales.numel() * self.scales.element_size()
        total = packed + scales
        return {
            "original_fp16_bytes": original,
            "packed_bytes": packed,
            "scale_bytes": scales,
            "total_bytes": total,
            "packed_compression": original / packed,
            "total_compression": original / total,
        }
