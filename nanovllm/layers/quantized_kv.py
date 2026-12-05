import torch
import triton
import triton.language as tl


KV_STORAGE_DTYPES = {
    "int8": torch.int8,
    "fp8": torch.float8_e4m3fn,
    "int4": torch.uint8,
}


def storage_width(head_dim: int, cache_format: str) -> int:
    return head_dim // 2 if cache_format == "int4" else head_dim


@triton.jit
def _store_vector(SOURCE, CACHE, SCALE, src_offset, slot_head, D: tl.constexpr, FORMAT: tl.constexpr):
    channels = tl.arange(0, D)
    values = tl.load(SOURCE + src_offset + channels).to(tl.float32)
    if FORMAT == "fp8":
        limit = 448.0
    elif FORMAT == "int4":
        limit = 7.0
    else:
        limit = 127.0
    scale = tl.maximum(tl.max(tl.abs(values), axis=0) / limit, 1e-12)
    quantized = tl.minimum(tl.maximum(values / scale, -limit), limit)
    if FORMAT == "int4":
        values_nibbles = (tl.floor(quantized + 0.5) + 8).to(tl.uint8)
        low, high = tl.split(tl.reshape(values_nibbles, (D // 2, 2)))
        tl.store(CACHE + slot_head * (D // 2) + tl.arange(0, D // 2), low | (high << 4))
    elif FORMAT == "int8":
        tl.store(CACHE + slot_head * D + channels, tl.floor(quantized + 0.5).to(tl.int8))
    else:
        tl.store(CACHE + slot_head * D + channels, quantized.to(CACHE.dtype.element_ty))
    tl.store(SCALE + slot_head, scale)


@triton.jit
def _store_quantized(
    KEY, VALUE, KEY_CACHE, VALUE_CACHE, KEY_SCALE, VALUE_SCALE, SLOT,
    KEY_STRIDE: tl.constexpr, VALUE_STRIDE: tl.constexpr,
    HEADS: tl.constexpr, D: tl.constexpr, FORMAT: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(SLOT + token)
    if slot >= 0:
        slot_head = slot * HEADS + head
        _store_vector(KEY, KEY_CACHE, KEY_SCALE, token * KEY_STRIDE + head * D, slot_head, D, FORMAT)
        _store_vector(VALUE, VALUE_CACHE, VALUE_SCALE, token * VALUE_STRIDE + head * D, slot_head, D, FORMAT)


def store_quantized(key, value, key_cache, value_cache, key_scale, value_scale, slots, cache_format):
    tokens, heads, head_dim = key.shape
    _store_quantized[(tokens, heads)](
        key, value, key_cache, value_cache, key_scale, value_scale, slots,
        key.stride(0), value.stride(0), heads, head_dim, cache_format,
    )


def read_quantized(cache, scales, slots, cache_format, dtype):
    if cache_format == "fp8":
        values = cache.view(torch.uint8).flatten(0, 1).index_select(0, slots)
        values = values.view(torch.float8_e4m3fn).float()
    elif cache_format == "int4":
        values = cache.flatten(0, 1).index_select(0, slots)
        low = values & 15
        high = values >> 4
        values = torch.stack((low, high), dim=-1).flatten(-2).to(torch.float32) - 8
    else:
        values = cache.flatten(0, 1).index_select(0, slots).float()
    return (values * scales.flatten(0, 1).index_select(0, slots).unsqueeze(-1)).to(dtype)


@triton.jit
def _load_vector(CACHE, SCALE, slot_heads, columns, active, D: tl.constexpr, FORMAT: tl.constexpr):
    if FORMAT == "int4":
        packed = tl.load(CACHE + slot_heads[:, None] * (D // 2) + columns[None, :] // 2,
                         mask=active[:, None], other=0).to(tl.int32)
        values = ((packed >> ((columns[None, :] % 2) * 4)) & 15).to(tl.float32) - 8
    else:
        packed = tl.load(CACHE + slot_heads[:, None] * D + columns[None, :],
                         mask=active[:, None], other=0)
        if FORMAT == "fp8":
            packed = packed.to(tl.float8e4nv, bitcast=True)
        values = packed.to(tl.float32)
    scales = tl.load(SCALE + slot_heads, mask=active, other=0).to(tl.float32)
    return values * scales[:, None]


@triton.jit
def _paged_partition(
    QUERY, KEYS, VALUES, KEY_SCALE, VALUE_SCALE, TABLES, LENGTHS, PART, MAXIMA, NORMS,
    Q_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    QUERY_LEN: tl.constexpr, SPLITS: tl.constexpr, TILE: tl.constexpr,
    SCALE: tl.constexpr, FORMAT: tl.constexpr,
):
    query_row = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    seq = query_row // QUERY_LEN
    position = query_row % QUERY_LEN
    length = tl.maximum(0, tl.load(LENGTHS + seq) - QUERY_LEN + position + 1)
    kv_head = head // (Q_HEADS // KV_HEADS)
    columns = tl.arange(0, D)
    query = tl.load(QUERY + query_row * Q_STRIDE + head * HEAD_STRIDE + columns).to(tl.float32)
    span = tl.cdiv(length, SPLITS * TILE) * TILE
    local_max = -1.0e30
    normalizer = 0.0
    accumulated = tl.full((D,), 0.0, tl.float32)

    for start in range(split * span, tl.minimum((split + 1) * span, length), TILE):
        offsets = start + tl.arange(0, TILE)
        active = offsets < length
        pages = tl.load(TABLES + seq * TABLE_STRIDE + offsets // PAGE, mask=active, other=0)
        slot_heads = (pages * PAGE + offsets % PAGE) * KV_HEADS + kv_head
        key = _load_vector(KEYS, KEY_SCALE, slot_heads, columns, active, D, FORMAT)
        value = _load_vector(VALUES, VALUE_SCALE, slot_heads, columns, active, D, FORMAT)
        logits = tl.sum(key * query[None, :], axis=1) * SCALE
        logits = tl.where(active, logits, -1.0e30)
        new_max = tl.maximum(local_max, tl.max(logits, axis=0))
        rescale = tl.exp(local_max - new_max)
        weights = tl.where(active, tl.exp(logits - new_max), 0.0)
        accumulated = accumulated * rescale + tl.sum(weights[:, None] * value, axis=0)
        normalizer = normalizer * rescale + tl.sum(weights, axis=0)
        local_max = new_max

    offset = (query_row * Q_HEADS + head) * SPLITS + split
    tl.store(PART + offset * D + columns, accumulated)
    tl.store(MAXIMA + offset, local_max)
    tl.store(NORMS + offset, normalizer)


@triton.jit
def _combine_partitions(PART, MAXIMA, NORMS, OUTPUT, D: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    parts = tl.arange(0, SPLITS)
    dims = tl.arange(0, D)
    offsets = row * SPLITS + parts
    maxima = tl.load(MAXIMA + offsets)
    scale = tl.exp(maxima - tl.max(maxima, axis=0))
    normalizer = tl.sum(scale * tl.load(NORMS + offsets), axis=0)
    sums = tl.load(PART + offsets[:, None] * D + dims[None, :])
    result = tl.sum(sums * scale[:, None], axis=0) / tl.maximum(normalizer, 1e-20)
    tl.store(OUTPUT + row * D + dims, result)


def paged_attention(query, keys, values, key_scale, value_scale, block_tables, cache_lengths, query_len, scale,
                    cache_format, splits=4):
    rows, heads, head_dim = query.shape
    page_size, kv_heads = keys.shape[1:3]
    partial = torch.empty((rows, heads, splits, head_dim), dtype=torch.float32, device=query.device)
    maxima = torch.empty((rows, heads, splits), dtype=torch.float32, device=query.device)
    normalizers = torch.empty_like(maxima)
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    if cache_format == "fp8":
        keys = keys.view(torch.uint8)
        values = values.view(torch.uint8)
    _paged_partition[(rows, heads, splits)](
        query, keys, values, key_scale, value_scale, block_tables, cache_lengths, partial, maxima, normalizers,
        query.stride(0), query.stride(1), block_tables.stride(0), heads, kv_heads, head_dim, page_size,
        query_len, splits, 32, scale, cache_format, num_warps=4,
    )
    _combine_partitions[(rows * heads,)](partial, maxima, normalizers, output, head_dim, splits)
    return output
