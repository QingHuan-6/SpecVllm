from dataclasses import dataclass, field
from collections.abc import Callable
import torch


@dataclass(slots=True)
class TreeContext:
    prefix_blocks: torch.Tensor
    prefix_length: int
    mask: torch.Tensor
    prefix_slots: torch.Tensor | None = None
    updates: list[tuple[torch.Tensor, torch.Tensor, Callable]] = field(default_factory=list)


# 一次模型前向共用的批次信息。ModelRunner 在前向前设置，用完后清空。
@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    # prefill 展平多个请求，用累积长度和最大长度告诉 attention 每段从哪里开始、到哪里结束。
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    # slot_mapping 说明每个新 token 的 K/V 写到哪里。context_lens 给出 decode 每条请求的可读长度。
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    decode_query_len: int = 1
    tree: TreeContext | None = None
    cache_read_slots: torch.Tensor | None = None
    completed_page_slots: torch.Tensor | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0,
                slot_mapping=None, context_lens=None, block_tables=None, decode_query_len=1, tree=None,
                cache_read_slots=None, completed_page_slots=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping,
                       context_lens, block_tables, decode_query_len, tree, cache_read_slots, completed_page_slots)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
