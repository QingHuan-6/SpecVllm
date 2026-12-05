import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.layers.quantized_kv import paged_attention, read_quantized, store_quantized
from nanovllm.layers.sparse_kv import quest_pages, summarize_pages
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    # Triton 启动多个 GPU 程序，每个程序处理一个 token，把它的所有 KV 头写到指定 slot。
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    # -1 表示 CUDA Graph 为凑齐批次形状而补出的行，直接跳过写入。
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # 新 K/V 的形状为 [token 数, KV 头数, 头维度]，把后两维合在一起便于复制。
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        self.k_scale = self.v_scale = None
        self.cache_format = "auto"
        self.kv_attention_splits = 4
        self.quest_budget = None
        self.page_minima = self.page_maxima = None

    def write_cache(self, k: torch.Tensor, v: torch.Tensor, slots: torch.Tensor):
        if self.cache_format == "auto":
            store_kvcache(k, v, self.k_cache, self.v_cache, slots)
        else:
            store_quantized(k, v, self.k_cache, self.v_cache, self.k_scale, self.v_scale, slots, self.cache_format)

    def read_cache(self, slots: torch.Tensor, dtype: torch.dtype):
        return (
            read_quantized(self.k_cache, self.k_scale, slots, self.cache_format, dtype),
            read_quantized(self.v_cache, self.v_scale, slots, self.cache_format, dtype),
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, cache_written: bool = False):
        # Q 像查询，K 用来计算匹配程度，V 是按匹配权重汇总的内容。这里缓存 K/V 供后续 token 使用。
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if context.tree is not None:
            tree = context.tree
            if tree.prefix_slots is None:
                prefix_k = k_cache.index_select(0, tree.prefix_blocks).flatten(0, 1)[:tree.prefix_length]
                prefix_v = v_cache.index_select(0, tree.prefix_blocks).flatten(0, 1)[:tree.prefix_length]
            else:
                prefix_k, prefix_v = self.read_cache(tree.prefix_slots, q.dtype)
            keys = torch.cat((prefix_k, k), dim=0).transpose(0, 1).unsqueeze(0)
            values = torch.cat((prefix_v, v), dim=0).transpose(0, 1).unsqueeze(0)
            result = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0), keys, values, attn_mask=tree.mask,
                scale=self.scale, enable_gqa=self.num_heads != self.num_kv_heads,
            )
            # 分支 KV 暂存在独立张量，等目标模型选定路径后再写回分页缓存。
            tree.updates.append((k, v, self.write_cache))
            return result.squeeze(0).transpose(0, 1)
        if k_cache.numel() and v_cache.numel():
            if not cache_written:
                self.write_cache(k, v, context.slot_mapping)
            if self.quest_budget is not None:
                end_slots = context.completed_page_slots if context.is_prefill else context.slot_mapping
                if end_slots is not None:
                    summarize_pages(k_cache, end_slots, self.page_minima, self.page_maxima)
        # prefill 可同时计算多个新位置的注意力。已有历史时通过块表读取缓存，否则直接用本轮的 K/V。
        if context.is_prefill:
            block_tables = context.block_tables
            if context.cache_read_slots is not None:
                k, v = self.read_cache(context.cache_read_slots, q.dtype)
                block_tables = None
            elif block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=block_tables)
        # 普通 decode 每条请求查询一个位置。投机验证也可用该路径一次查询多个位置。
        elif self.cache_format != "auto":
            o = paged_attention(q, k_cache, v_cache, self.k_scale, self.v_scale,
                                context.block_tables, context.context_lens, context.decode_query_len,
                                self.scale, self.cache_format, self.kv_attention_splits)
        else:    # decode
            query = q.reshape(-1, context.decode_query_len, q.size(-2), q.size(-1))
            tables, lengths = context.block_tables, context.context_lens
            if self.quest_budget is not None:
                tables, lengths = quest_pages(q, tables, lengths, self.page_minima, self.page_maxima,
                                              k_cache.shape[1], self.quest_budget)
            o = flash_attn_with_kvcache(query, k_cache, v_cache,
                                        cache_seqlens=lengths, block_table=tables,
                                        softmax_scale=self.scale, causal=True).reshape_as(q)
        return o
