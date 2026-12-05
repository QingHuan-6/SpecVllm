import torch
import triton
import triton.language as tl


def window_table(blocks, budget):
    if len(blocks) <= budget:
        return blocks
    return blocks[:1] + blocks[-(budget - 1):]


@triton.jit
def _summarize_pages(KEYS, END_SLOTS, MINIMA, MAXIMA, PAGE: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr):
    slot = tl.load(END_SLOTS + tl.program_id(0))
    head = tl.program_id(1)
    if (slot >= 0) & (slot % PAGE == PAGE - 1):
        page_id = slot // PAGE
        offsets = tl.arange(0, PAGE)
        columns = tl.arange(0, D)
        keys = tl.load(KEYS + ((page_id * PAGE + offsets[:, None]) * HEADS + head) * D + columns[None, :])
        begin = (page_id * HEADS + head) * D
        tl.store(MINIMA + begin + columns, tl.min(keys.to(tl.float32), axis=0))
        tl.store(MAXIMA + begin + columns, tl.max(keys.to(tl.float32), axis=0))


def summarize_pages(keys, last_slots, minima, maxima):
    page, heads, head_dim = keys.shape[1:]
    _summarize_pages[(last_slots.numel(), heads)](keys, last_slots, minima, maxima, page, heads, head_dim, num_warps=8)


@triton.jit
def _page_scores(
    QUERY, TABLES, LENGTHS, MINIMA, MAXIMA, SCORES,
    Q_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr, WIDTH: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    PAGE: tl.constexpr, Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
):
    seq = tl.program_id(0)
    page_index = tl.program_id(1)
    valid_pages = tl.cdiv(tl.load(LENGTHS + seq), PAGE)
    score = -float("inf")
    if (page_index == 0) | (page_index == valid_pages - 1):
        score = float("inf")
    elif page_index < valid_pages:
        page = tl.load(TABLES + seq * TABLE_STRIDE + page_index)
        heads = tl.arange(0, Q_HEADS)
        dims = tl.arange(0, D)
        query = tl.load(QUERY + seq * Q_STRIDE + heads[:, None] * HEAD_STRIDE + dims[None, :]).to(tl.float32)
        kv_heads = heads // (Q_HEADS // KV_HEADS)
        offset = (page * KV_HEADS + kv_heads[:, None]) * D + dims[None, :]
        low = tl.load(MINIMA + offset).to(tl.float32)
        high = tl.load(MAXIMA + offset).to(tl.float32)
        # 每个通道分别取 q*k 的上界，再取所有查询头的最大页分数。
        score = tl.max(tl.sum(tl.maximum(query * low, query * high), axis=1), axis=0)
    tl.store(SCORES + seq * WIDTH + page_index, score)


def quest_pages(query, tables, lengths, minima, maxima, page_size, budget):
    batch, width = tables.shape
    if width <= budget:
        return tables, lengths
    heads, head_dim = query.shape[1:]
    kv_heads = minima.shape[1]
    scores = torch.empty((batch, width), dtype=torch.float32, device=query.device)
    _page_scores[(batch, width)](query, tables, lengths, minima, maxima, scores,
                                 query.stride(0), query.stride(1), width, tables.stride(0),
                                 page_size, heads, kv_heads, head_dim)
    # 按逻辑块顺序还原选中页。最后一个有效块仍在末尾，FlashAttention 可按有效长度屏蔽尾部空位。
    selected = scores.topk(budget, dim=1, sorted=False).indices.sort(dim=1).values
    valid_pages = (lengths + page_size - 1) // page_size
    retained_lengths = lengths - (valid_pages - budget).clamp_min(0) * page_size
    return tables.gather(1, selected), retained_lengths
