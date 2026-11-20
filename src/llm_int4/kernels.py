"""Own Triton quantization + packing kernel (no third-party quantizer)."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def quantize_pack_kernel(
    w_ptr,
    packed_ptr,
    scale_ptr,
    K: tl.constexpr,
    STRIDE_ROW: tl.constexpr,
    STRIDE_COL: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUPS_PER_PROGRAM: tl.constexpr,
):
    groups_per_row = tl.cdiv(K, GROUP_SIZE)
    programs_per_row = tl.cdiv(groups_per_row, GROUPS_PER_PROGRAM)
    pid = tl.program_id(0)
    row = pid // programs_per_row
    group_start = (pid % programs_per_row) * GROUPS_PER_PROGRAM
    group = group_start + tl.arange(0, GROUPS_PER_PROGRAM)
    pair = tl.arange(0, GROUP_SIZE // 2)
    col_even = group[:, None] * GROUP_SIZE + 2 * pair[None, :]
    col_odd = col_even + 1
    even = tl.load(
        w_ptr + row * STRIDE_ROW + col_even * STRIDE_COL,
        mask=col_even < K,
        other=0.0,
    ).to(tl.float32)
    odd = tl.load(
        w_ptr + row * STRIDE_ROW + col_odd * STRIDE_COL,
        mask=col_odd < K,
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(even), axis=1), tl.max(tl.abs(odd), axis=1))
    scale = tl.maximum(tl.div_rn(amax, 7.0), 5.960464477539063e-08)
    scale = tl.where(amax == 0.0, 1.0, scale).to(tl.float16)
    # Quantization uses exactly the FP16 scale which is written to memory.
    denominator = scale.to(tl.float32)[:, None]
    q_even = libdevice.nearbyint(tl.div_rn(even, denominator))
    q_odd = libdevice.nearbyint(tl.div_rn(odd, denominator))
    q_even = tl.minimum(tl.maximum(q_even, -7.0), 7.0).to(tl.int32)
    q_odd = tl.minimum(tl.maximum(q_odd, -7.0), 7.0).to(tl.int32)
    bits = (q_even & 15) | ((q_odd & 15) << 4)
    packed_col = group[:, None] * (GROUP_SIZE // 2) + pair[None, :]
    tl.store(
        packed_ptr + row * tl.cdiv(K, 2) + packed_col,
        bits.to(tl.int8),
        mask=col_even < K,
    )
    tl.store(scale_ptr + row * groups_per_row + group, scale, mask=group < groups_per_row)
