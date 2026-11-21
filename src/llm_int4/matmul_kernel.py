"""Tiled W4A16 matmul with fused signed INT4 decode and group scaling."""

import triton
import triton.language as tl


@triton.jit
def int4_matmul_kernel(
    x_ptr, packed_ptr, scale_ptr, out_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    X_STRIDE_M: tl.constexpr, X_STRIDE_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for block in range(tl.cdiv(K, BLOCK_K)):
        kk = block * BLOCK_K + inner
        x = tl.load(
            x_ptr + rows[:, None] * X_STRIDE_M + kk[None, :] * X_STRIDE_K,
            mask=(rows[:, None] < M) & (kk[None, :] < K), other=0.0,
        )
        # W is stored [N, K]; construct the transposed [BLOCK_K, BLOCK_N] tile.
        byte = tl.load(
            packed_ptr + cols[None, :] * tl.cdiv(K, 2) + kk[:, None] // 2,
            mask=(cols[None, :] < N) & (kk[:, None] < K), other=0,
        ).to(tl.int32)
        nibble = (byte >> ((kk[:, None] % 2) * 4)) & 15
        signed = ((nibble ^ 8) - 8).to(tl.float32)
        scale = tl.load(
            scale_ptr + cols[None, :] * tl.cdiv(K, GROUP_SIZE) + kk[:, None] // GROUP_SIZE,
            mask=(cols[None, :] < N) & (kk[:, None] < K), other=0.0,
        ).to(tl.float32)
        w = (signed * scale).to(tl.bfloat16)
        acc = tl.dot(x, w, acc)
    tl.store(
        out_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16),
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def int4_matmul_paired_kernel(
    x_ptr, packed_ptr, scale_ptr, out_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    X_STRIDE_M: tl.constexpr, X_STRIDE_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Read each packed byte once, along contiguous K, then transpose the tile.

    Unlike the first correctness kernel, the load has shape [N, K/2]. Adjacent
    lanes read adjacent bytes of a weight row. tl.join restores the even/odd
    order locally; the BF16 [K,N] tile feeds Tensor Cores without global unpack.
    """
    mm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    nn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)
    pairs = tl.arange(0, BLOCK_K // 2)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in range(tl.cdiv(K, BLOCK_K)):
        inner = block * BLOCK_K + kk
        even = block * BLOCK_K + 2 * pairs
        x = tl.load(x_ptr + mm[:, None] * X_STRIDE_M + inner[None, :] * X_STRIDE_K,
                    mask=(mm[:, None] < M) & (inner[None, :] < K), other=0)
        byte = tl.load(packed_ptr + nn[:, None] * tl.cdiv(K, 2) + even[None, :] // 2,
                       mask=(nn[:, None] < N) & (even[None, :] < K), other=0).to(tl.int32)
        low = ((byte & 15) ^ 8) - 8
        high = (((byte >> 4) & 15) ^ 8) - 8
        signed = tl.join(low, high).reshape((BLOCK_N, BLOCK_K)).to(tl.float32)
        scales = tl.load(scale_ptr + nn[:, None] * tl.cdiv(K, GROUP_SIZE) + inner[None, :] // GROUP_SIZE,
                         mask=(nn[:, None] < N) & (inner[None, :] < K), other=0).to(tl.float32)
        w = (signed * scales).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(out_ptr + mm[:, None] * N + nn[None, :], acc.to(tl.bfloat16),
             mask=(mm[:, None] < M) & (nn[None, :] < N))
