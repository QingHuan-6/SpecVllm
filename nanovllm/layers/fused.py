import torch
import triton
import triton.language as tl


@triton.jit
def _paired_norm_rope(SOURCE, WEIGHT, OUTPUT, CACHED_K, CACHED_V, VALUE,
                      source_offset, output_offset, value_offset, cache_offset, slot, cos, sin,
                      half, D: tl.constexpr, EPS: tl.constexpr, STORE: tl.constexpr):
    first = tl.load(SOURCE + source_offset + half).to(tl.float32)
    second = tl.load(SOURCE + source_offset + half + D // 2).to(tl.float32)
    factor = tl.rsqrt(tl.sum(first * first + second * second, axis=0) / D + EPS)
    w1 = tl.load(WEIGHT + half).to(tl.float32)
    w2 = tl.load(WEIGHT + half + D // 2).to(tl.float32)
    dtype = SOURCE.dtype.element_ty
    a = ((first * factor).to(dtype).to(tl.float32) * w1).to(dtype).to(tl.float32)
    b = ((second * factor).to(dtype).to(tl.float32) * w2).to(dtype).to(tl.float32)
    rotated_first = (a * cos - b * sin).to(dtype)
    rotated_second = (b * cos + a * sin).to(dtype)
    tl.store(OUTPUT + output_offset + half, rotated_first)
    tl.store(OUTPUT + output_offset + half + D // 2, rotated_second)
    if STORE:
        if slot >= 0:
            tl.store(CACHED_K + cache_offset + half, rotated_first)
            tl.store(CACHED_K + cache_offset + half + D // 2, rotated_second)
            tl.store(CACHED_V + cache_offset + half, tl.load(VALUE + value_offset + half))
            tl.store(CACHED_V + cache_offset + half + D // 2, tl.load(VALUE + value_offset + half + D // 2))


@triton.jit
def _qk_norm_rope(
    QUERY, KEY, VALUE, Q_WEIGHT, K_WEIGHT, POSITION, COEFFICIENTS, Q_OUT, K_OUT, K_CACHE, V_CACHE, SLOTS,
    Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr, Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr, STORE: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    half = tl.arange(0, D // 2)
    position = tl.load(POSITION + token)
    cos = tl.load(COEFFICIENTS + position * D + half)
    sin = tl.load(COEFFICIENTS + position * D + half + D // 2)
    if head < Q_HEADS:
        _paired_norm_rope(QUERY, Q_WEIGHT, Q_OUT, K_CACHE, V_CACHE, VALUE, token * Q_STRIDE + head * D,
                          (token * Q_HEADS + head) * D, 0, 0, -1, cos, sin, half, D, EPS, False)
    else:
        kv_head = head - Q_HEADS
        slot = tl.load(SLOTS + token) if STORE else -1
        _paired_norm_rope(KEY, K_WEIGHT, K_OUT, K_CACHE, V_CACHE, VALUE, token * K_STRIDE + kv_head * D,
                          (token * KV_HEADS + kv_head) * D, token * V_STRIDE + kv_head * D,
                          (slot * KV_HEADS + kv_head) * D, slot, cos, sin, half, D, EPS, STORE)


def qk_norm_rope(query, key, value, q_weight, k_weight, positions, coefficients, eps, cache=None):
    tokens, q_heads, head_dim = query.shape
    kv_heads = key.shape[1]
    q_out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    k_out = torch.empty(key.shape, dtype=key.dtype, device=key.device)
    k_cache, v_cache, slots = cache if cache is not None else (None, None, None)
    _qk_norm_rope[(tokens, q_heads + kv_heads)](
        query, key, value, q_weight, k_weight, positions, coefficients, q_out, k_out, k_cache, v_cache, slots,
        query.stride(0), key.stride(0), value.stride(0), q_heads, kv_heads, head_dim, eps, cache is not None,
        num_warps=4, enable_fp_fusion=False,
    )
    return q_out, k_out


@triton.jit
def _silu_mul(VALUES, OUTPUT, WIDTH: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    gate = tl.load(VALUES + row * STRIDE + cols, cols < WIDTH, other=0).to(tl.float32)
    up = tl.load(VALUES + row * STRIDE + WIDTH + cols, cols < WIDTH, other=0).to(tl.float32)
    silu = (gate * tl.sigmoid(gate)).to(VALUES.dtype.element_ty).to(tl.float32)
    tl.store(OUTPUT + row * WIDTH + cols, silu * up, cols < WIDTH)


def silu_and_mul(values):
    tokens, features = values.shape
    width = features // 2
    output = torch.empty((tokens, width), dtype=values.dtype, device=values.device)
    tile = 1024
    _silu_mul[(tokens, triton.cdiv(width, tile))](values, output, width, values.stride(0), tile)
    return output
